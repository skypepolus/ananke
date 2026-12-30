#!/usr/bin/env python3
"""Convert a Qwen3.5 checkpoint (Qwen3.8-27B) into Moirae FP16, Q8_0 or Q4_K_M AOT weights.

The language model only: the vision tower (model.visual.*, which convert_vision_aot.py writes to a
file of its own) and the multi-token-prediction head (mtp.*) are not written. Dimensions come from config.json and are checked against the structure the
engine implements, so a small checkpoint of the same architecture converts the same way.

The AOT file holds what the engine reads, not what the checkpoint stores:

  * RMSNorm weights are zero-centred in the checkpoint (the layer multiplies by 1 + w); the file
    holds 1 + w as FP32, so the engine's ordinary RMSNorm applies.
  * The attention q_proj stores the query and its output gate interleaved per head; the file holds
    them as two matrices, attn_q and attn_gate, so each is an ordinary GEMM.
  * The Gated DeltaNet decay is written as -exp(A_log) in FP32, and its depthwise convolution
    kernel as [channels, taps] in FP32.

Tensor names (blk.N.* for layer N, FP16/Q8_0 where "matrix"):

  token_embd.weight, output_norm.weight, output.weight
  every layer:        attn_norm.weight, ffn_norm.weight, ffn_gate/up/down.weight
  full attention:     attn_q.weight, attn_gate.weight, attn_k.weight, attn_v.weight,
                      attn_output.weight, attn_q_norm.weight, attn_k_norm.weight
  Gated DeltaNet:     ssm_qkv.weight, ssm_z.weight, ssm_out.weight, ssm_alpha.weight and
                      ssm_beta.weight (small, always FP16), ssm_conv1d.weight, ssm_decay,
                      ssm_dt_bias, ssm_norm.weight
"""

import argparse
import json
import struct
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError as error:
    raise SystemExit("numpy is required; install tools/qwen_export/requirements.txt first.") from error

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen_export"))
import q8_0  # noqa: E402
import kquant  # noqa: E402

PAGE_SIZE_BYTES = 16384
HEADER_SIZE = 32
TENSOR_ENTRY_SIZE = 64
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
PRECISIONS = ("fp16", "q8_0", "q8_0-as-fp16", "q4_k_m")
LINEAR, FULL = "linear_attention", "full_attention"
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4}
SKIPPED_PREFIXES = ("model.visual.", "visual.", "mtp.")


def align_offset(offset):
    return (offset + PAGE_SIZE_BYTES - 1) & ~(PAGE_SIZE_BYTES - 1)


def load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read JSON from {path}: {error}") from error


class Dimensions:
    """The architecture of a checkpoint, from its config.json."""

    def __init__(self, config):
        text = config.get("text_config", config)
        required = {"model_type": ("qwen3_5_text", "qwen3_5"), "hidden_act": ("silu",),
                    "attn_output_gate": (True,), "attention_bias": (False,)}
        for key, allowed in required.items():
            if text.get(key) not in allowed:
                raise ValueError(f"Unsupported config value {key}: got {text.get(key)!r}, "
                                 f"expected one of {allowed!r}")
        if text.get("tie_word_embeddings", config.get("tie_word_embeddings")) is not False:
            raise ValueError("Unsupported config value tie_word_embeddings: the engine needs a separate lm_head")
        self.layers = text["num_hidden_layers"]
        self.layer_types = list(text["layer_types"])
        if len(self.layer_types) != self.layers or any(t not in (LINEAR, FULL) for t in self.layer_types):
            raise ValueError("layer_types must name linear_attention or full_attention for every layer")
        self.hidden = text["hidden_size"]
        self.mlp = text["intermediate_size"]
        self.vocab = text["vocab_size"]
        self.heads = text["num_attention_heads"]
        self.kv_heads = text["num_key_value_heads"]
        self.head_dim = text["head_dim"]
        self.rms_eps = text["rms_norm_eps"]
        rope = text.get("rope_parameters") or {}
        self.rope_theta = rope.get("rope_theta", text.get("rope_theta"))
        self.rope_type = rope.get("rope_type", rope.get("type", "default"))
        if self.rope_type not in ("default", "yarn"):
            raise ValueError("Unsupported rope_type %r: the engine supports default and yarn" % self.rope_type)
        self.rope_factor = rope.get("factor", 1.0)
        self.rope_original_max_position_embeddings = rope.get("original_max_position_embeddings")
        self.rope_beta_fast = rope.get("beta_fast", 32.0)
        self.rope_beta_slow = rope.get("beta_slow", 1.0)
        self.rope_attention_factor = rope.get("attention_factor")
        self.rope_truncate = rope.get("truncate", True)
        self.rope_mscale = rope.get("mscale")
        self.rope_mscale_all_dim = rope.get("mscale_all_dim")
        if self.rope_type == "yarn" and (
                not isinstance(self.rope_factor, (int, float)) or self.rope_factor < 1 or
                not isinstance(self.rope_original_max_position_embeddings, int) or
                self.rope_original_max_position_embeddings <= 0):
            raise ValueError("yarn needs factor >= 1 and original_max_position_embeddings")
        self.mrope_sections = list(rope.get("mrope_section", (11, 11, 10)))
        if len(self.mrope_sections) != 3 or not rope.get("mrope_interleaved", True):
            raise ValueError("only the interleaved multimodal rotary embedding with three sections is supported")
        self.rotary = text.get("partial_rotary_factor", rope.get("partial_rotary_factor"))
        self.conv_kernel = text["linear_conv_kernel_dim"]
        self.k_heads = text["linear_num_key_heads"]
        self.v_heads = text["linear_num_value_heads"]
        self.k_dim = text["linear_key_head_dim"]
        self.v_dim = text["linear_value_head_dim"]
        if self.v_heads % self.k_heads or self.heads % self.kv_heads:
            raise ValueError("head counts must divide: value heads by key heads, query heads by kv heads")
        self.key_total = self.k_heads * self.k_dim
        self.value_total = self.v_heads * self.v_dim
        self.conv_channels = 2 * self.key_total + self.value_total

    def as_dict(self):
        return {key: value for key, value in vars(self).items() if key != "layer_types"}


class Checkpoint:
    """Safetensors shards of a checkpoint, read tensor by tensor.

    Local files by default. With a `provider` (tools/aot_install.py's HubShardProvider, or anything with
    `header(shard) -> (data_start, header)` and `open(shard) -> file with seek/read/close`) the shards are read
    over the network, tensor by tensor, and never stored; the index and config.json are still read from `directory`.
    """

    def __init__(self, directory, provider=None):
        self.directory = Path(directory)
        self.provider = provider
        index_path = self.directory / "model.safetensors.index.json"
        if index_path.is_file():
            weight_map = load_json(index_path).get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError("model.safetensors.index.json has no weight_map")
            shards = sorted(set(weight_map.values()))
        else:
            shards = ["model.safetensors"]
        self.tensors = {}
        for shard in shards:
            if provider is not None:
                path = shard
                start, header = provider.header(shard)
            else:
                path = self.directory / shard
                if not path.is_file():
                    raise ValueError(f"Missing shard: {path}")
                with path.open("rb") as file:
                    (size,) = struct.unpack("<Q", file.read(8))
                    if not 0 < size <= path.stat().st_size - 8:
                        raise ValueError(f"{path} has an invalid Safetensors header size")
                    header = json.loads(file.read(size))
                start = 8 + size
            for name, info in header.items():
                if name != "__metadata__":
                    self.tensors[name] = (path, start, info)

    def __contains__(self, name):
        return name in self.tensors

    def shape(self, name):
        return list(self.info(name)[2]["shape"])

    def info(self, name):
        if name not in self.tensors:
            raise ValueError(f"The checkpoint has no tensor {name}")
        path, start, info = self.tensors[name]
        dtype, shape, offsets = info.get("dtype"), info.get("shape"), info.get("data_offsets")
        if dtype not in DTYPE_BYTES:
            raise ValueError(f"{name} has unsupported dtype {dtype!r}")
        count = 1
        for dimension in shape:
            count *= dimension
        if offsets[1] - offsets[0] != count * DTYPE_BYTES[dtype]:
            raise ValueError(f"{name} has an inconsistent byte size")
        return path, start, info

    def read(self, name, first=0, count=None):
        """Float32 values of a tensor (from value `first`, `count` of them), flat."""
        path, start, info = self.info(name)
        total = 1
        for dimension in info["shape"]:
            total *= dimension
        count = total - first if count is None else count
        width = DTYPE_BYTES[info["dtype"]]
        with (self.provider.open(path) if self.provider is not None else path.open("rb")) as file:
            file.seek(start + info["data_offsets"][0] + first * width)
            raw = file.read(count * width)
        if len(raw) != count * width:
            raise ValueError(f"Short read for {name}")
        if info["dtype"] == "BF16":
            return (np.frombuffer(raw, dtype="<u2").astype("<u4") << 16).view("<f4")
        if info["dtype"] == "F16":
            return np.frombuffer(raw, dtype="<f2").astype("<f4")
        return np.frombuffer(raw, dtype="<f4").astype("<f4", copy=True)

    def stream(self, name, chunk_values):
        total = 1
        for dimension in self.shape(name):
            total *= dimension
        for first in range(0, total, chunk_values):
            yield self.read(name, first, min(chunk_values, total - first))


class Target:
    """One tensor of the AOT file: how it is stored, and how to produce its values."""

    def __init__(self, name, kind, shape, produce):
        self.name, self.kind, self.shape, self.produce = name, kind, shape, produce
        self.values = 1
        for dimension in shape:
            self.values *= dimension


def build_targets(dims, checkpoint):
    """The tensors of the AOT file, each with a producer of its float32 values.

    Without a checkpoint (None) only the names, kinds and shapes are meaningful.
    """
    named = checkpoint is None or "model.language_model.embed_tokens.weight" in checkpoint
    prefix = "model.language_model." if named else "model."
    targets = []

    def need(source, shape):
        if checkpoint is not None and checkpoint.shape(source) != list(shape):
            raise ValueError(f"{source} has shape {checkpoint.shape(source)}, expected {list(shape)}")
        return source

    def copy(source, shape):
        need(source, shape)
        return lambda chunk: checkpoint.stream(source, chunk)

    def whole(source, shape, transform):
        need(source, shape)
        return lambda chunk: iter([np.ascontiguousarray(transform(checkpoint.read(source))).reshape(-1)])

    def norm(source, size):  # zero-centred RMSNorm weight -> the multiplier itself
        return whole(source, [size], lambda w: w + np.float32(1.0))

    def add(name, kind, shape, produce):
        targets.append(Target(name, kind, shape, produce))

    add("token_embd.weight", "matrix", [dims.vocab, dims.hidden],
        copy(prefix + "embed_tokens.weight", [dims.vocab, dims.hidden]))
    add("output_norm.weight", "f32", [dims.hidden], norm(prefix + "norm.weight", dims.hidden))
    add("output.weight", "matrix", [dims.vocab, dims.hidden], copy("lm_head.weight", [dims.vocab, dims.hidden]))
    query_rows = dims.heads * dims.head_dim
    for layer, kind in enumerate(dims.layer_types):
        source = f"{prefix}layers.{layer}."
        name = f"blk.{layer}."
        add(name + "attn_norm.weight", "f32", [dims.hidden], norm(source + "input_layernorm.weight", dims.hidden))
        add(name + "ffn_norm.weight", "f32", [dims.hidden],
            norm(source + "post_attention_layernorm.weight", dims.hidden))
        for part, rows, cols in (("gate", dims.mlp, dims.hidden), ("up", dims.mlp, dims.hidden),
                                 ("down", dims.hidden, dims.mlp)):
            add(f"{name}ffn_{part}.weight", "matrix", [rows, cols],
                copy(f"{source}mlp.{part}_proj.weight", [rows, cols]))
        if kind == FULL:
            q_source = need(source + "self_attn.q_proj.weight", [2 * query_rows, dims.hidden])

            def split(part, q_source=q_source):
                # Per head the checkpoint stores the query rows, then the gate rows.
                return lambda chunk: iter([np.ascontiguousarray(
                    checkpoint.read(q_source).reshape(dims.heads, 2, dims.head_dim, dims.hidden)[:, part]
                ).reshape(-1)])

            add(name + "attn_q.weight", "matrix", [query_rows, dims.hidden], split(0))
            add(name + "attn_gate.weight", "matrix", [query_rows, dims.hidden], split(1))
            kv_rows = dims.kv_heads * dims.head_dim
            add(name + "attn_k.weight", "matrix", [kv_rows, dims.hidden],
                copy(source + "self_attn.k_proj.weight", [kv_rows, dims.hidden]))
            add(name + "attn_v.weight", "matrix", [kv_rows, dims.hidden],
                copy(source + "self_attn.v_proj.weight", [kv_rows, dims.hidden]))
            add(name + "attn_output.weight", "matrix", [dims.hidden, query_rows],
                copy(source + "self_attn.o_proj.weight", [dims.hidden, query_rows]))
            add(name + "attn_q_norm.weight", "f32", [dims.head_dim],
                norm(source + "self_attn.q_norm.weight", dims.head_dim))
            add(name + "attn_k_norm.weight", "f32", [dims.head_dim],
                norm(source + "self_attn.k_norm.weight", dims.head_dim))
        else:
            linear = source + "linear_attn."
            add(name + "ssm_qkv.weight", "matrix", [dims.conv_channels, dims.hidden],
                copy(linear + "in_proj_qkv.weight", [dims.conv_channels, dims.hidden]))
            add(name + "ssm_z.weight", "matrix", [dims.value_total, dims.hidden],
                copy(linear + "in_proj_z.weight", [dims.value_total, dims.hidden]))
            add(name + "ssm_out.weight", "matrix", [dims.hidden, dims.value_total],
                copy(linear + "out_proj.weight", [dims.hidden, dims.value_total]))
            add(name + "ssm_alpha.weight", "f16", [dims.v_heads, dims.hidden],
                copy(linear + "in_proj_a.weight", [dims.v_heads, dims.hidden]))
            add(name + "ssm_beta.weight", "f16", [dims.v_heads, dims.hidden],
                copy(linear + "in_proj_b.weight", [dims.v_heads, dims.hidden]))
            add(name + "ssm_conv1d.weight", "f32", [dims.conv_channels, dims.conv_kernel],
                whole(linear + "conv1d.weight", [dims.conv_channels, 1, dims.conv_kernel], lambda w: w))
            add(name + "ssm_decay", "f32", [dims.v_heads],
                whole(linear + "A_log", [dims.v_heads], lambda a: -np.exp(a)))
            add(name + "ssm_dt_bias", "f32", [dims.v_heads], whole(linear + "dt_bias", [dims.v_heads], lambda b: b))
            add(name + "ssm_norm.weight", "f32", [dims.v_dim], whole(linear + "norm.weight", [dims.v_dim], lambda w: w))
    for target in targets:
        if len(target.name) >= 40:
            raise ValueError(f"Moirae tensor name is too long: {target.name}")
    return sorted(targets, key=lambda target: target.name)


def target_type(target, precision, layers):
    if target.kind == "f32":
        return GGML_TYPE_F32
    if target.kind == "matrix" and precision == "q8_0":
        return q8_0.GGML_TYPE_Q8_0
    if target.kind == "matrix" and precision == "q4_k_m":
        return kquant.tensor_type(target.name, target.values, layers, True)
    return GGML_TYPE_F16


def stored_size(target, precision, layers):
    type_id = target_type(target, precision, layers)
    if type_id == q8_0.GGML_TYPE_Q8_0:
        return q8_0.quantized_bytes(target.values)
    return kquant.stored_bytes(type_id, target.values)


def encode(values, target, precision):
    if target.type == GGML_TYPE_F32:
        return values.astype("<f4").tobytes()
    if target.type == q8_0.GGML_TYPE_Q8_0 or (
            precision == "q8_0-as-fp16" and target.kind == "matrix"):
        blocks = q8_0.quantize(values)
        return (q8_0.dequantize(blocks).astype("<f2") if precision == "q8_0-as-fp16" else blocks).tobytes()
    return values.astype("<f2").tobytes()


def convert(input_dir, output, precision="fp16", chunk_values=32 * 1024 * 1024,
            progress=None, provider=None, quantizer=None):
    input_dir, output = Path(input_dir), Path(output)
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}")
    dims = Dimensions(load_json(input_dir / "config.json"))
    checkpoint = Checkpoint(input_dir, provider)
    targets = build_targets(dims, checkpoint)
    if chunk_values % (kquant.BLOCK_VALUES if precision == "q4_k_m" else q8_0.BLOCK_VALUES):
        raise ValueError("chunk size must be a whole K-quant or Q8_0 block multiple")
    if precision == "q4_k_m" and not quantizer:
        raise ValueError("q4_k_m conversion needs moirae_quantize")
    offset = align_offset(HEADER_SIZE + len(targets) * TENSOR_ENTRY_SIZE)
    for target in targets:
        target.type = target_type(target, precision, dims.layers)
        target.offset, target.size = offset, stored_size(target, precision, dims.layers)
        offset = align_offset(offset + target.size)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb", buffering=0) as destination:
        destination.write(struct.pack("<4sIIIQQ", b"AOTW", 1, len(targets), 0, offset, 0))
        for target in targets:
            destination.write(struct.pack("<40sIIQQ", target.name.encode("ascii").ljust(40, b"\0"),
                                          target.type, 0, target.offset, target.size))
        position = destination.tell()
        for index, target in enumerate(targets, 1):
            destination.write(b"\0" * (target.offset - position))
            if target.type in (kquant.GGML_TYPE_Q4_K, kquant.GGML_TYPE_Q6_K):
                written = kquant.write_quantized(
                    destination, target.produce(chunk_values), target.values,
                    target.type, quantizer)
            else:
                written = 0
                for values in target.produce(chunk_values):
                    data = encode(values, target, precision)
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
    parser.add_argument("--precision", choices=PRECISIONS, default="fp16",
                        help="matrix format; q8_0-as-fp16 writes the Q8_0 values as FP16 for testing")
    parser.add_argument("--quantizer", type=Path,
                        help="moirae_quantize, required for direct q4_k_m conversion")
    parser.add_argument("--chunk-mib", type=int, default=64, help="values read at a time, in MiB of FP32")
    args = parser.parse_args()

    def progress(name, index, total):
        if index % 50 == 0 or index == total:
            print(f"  {index}/{total} {name}", file=sys.stderr)

    try:
        convert(args.input_dir, args.output, args.precision,
                args.chunk_mib * 1024 * 1024 // 4, progress,
                quantizer=args.quantizer)
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"Conversion failed: {error}") from error
    print(f"Export completed: {args.output}")


if __name__ == "__main__":
    main()
