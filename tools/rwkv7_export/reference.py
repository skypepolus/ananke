#!/usr/bin/env python3
"""NumPy reference inference for RWKVAOT7 recurrent decoding."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_tokenizer_aot import encode, parse_tokenizer  # noqa: E402


PRELUDE_SIZE = 64
MAGIC = b"RWKVAOT7"
VERSION = 1


def checked_matmul(left, right):
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = np.matmul(left, right)
    if not np.isfinite(result).all():
        raise FloatingPointError("non-finite RWKV matrix multiplication")
    return result


class RWKV7Weights:
    def __init__(self, path, expected_sha256=None):
        self.path = Path(path)
        values, metadata_raw = self._read_prelude()
        try:
            self.metadata = json.loads(metadata_raw)
        except json.JSONDecodeError as error:
            raise ValueError("invalid RWKV AOT metadata") from error
        if expected_sha256 and (
            self.metadata.get("source_model_sha256") != expected_sha256
        ):
            raise ValueError("RWKV source fingerprint does not match")
        data_offset = values[5]
        self.tensor_metadata = self.metadata.get("tensors")
        if not isinstance(self.tensor_metadata, list):
            raise ValueError("RWKV AOT metadata has no tensor table")
        self._mapping = np.memmap(self.path, mode="r", dtype=np.uint8)
        self.tensors = {}
        expected_end = data_offset
        seen = set()
        for entry in self.tensor_metadata:
            name = entry.get("name")
            if name in seen or entry.get("type") != "fp16":
                raise ValueError(f"invalid tensor table entry {name!r}")
            seen.add(name)
            offset, size, shape = (
                entry.get("offset"), entry.get("size"), entry.get("shape")
            )
            if (
                not isinstance(name, str)
                or not isinstance(offset, int)
                or offset != expected_end
                or not isinstance(size, int)
                or not isinstance(shape, list)
            ):
                raise ValueError(f"invalid tensor table entry {name!r}")
            if np.prod(shape, dtype=np.int64) * 2 != size:
                raise ValueError(f"invalid tensor size for {name}")
            self.tensors[name] = np.ndarray(
                tuple(shape), dtype="<f2", buffer=self._mapping,
                offset=offset,
            )
            expected_end += size

    def _read_prelude(self):
        with self.path.open("rb") as source:
            prelude = source.read(PRELUDE_SIZE)
            if len(prelude) != PRELUDE_SIZE:
                raise ValueError("short RWKV AOT prelude")
            values = struct.unpack("<8sIIQQQQQ8s", prelude)
            if values[0] != MAGIC or values[1] != VERSION:
                raise ValueError("not a supported RWKV AOT file")
            metadata_offset, metadata_size, _, file_size = values[3:7]
            if metadata_offset != PRELUDE_SIZE:
                raise ValueError("invalid RWKV metadata offset")
            if file_size != self.path.stat().st_size:
                raise ValueError("invalid RWKV AOT file size")
            source.seek(metadata_offset)
            metadata_raw = source.read(metadata_size)
        return values, metadata_raw

    @property
    def config(self):
        return self.metadata["model"]


class RWKV7State:
    def __init__(self, config):
        layers = config["num_hidden_layers"]
        hidden = config["hidden_size"]
        heads = config["num_heads"]
        head_dim = config["head_dim"]
        self.channel = np.zeros((layers, hidden), dtype=np.float32)
        self.time_shift = np.zeros((layers, hidden), dtype=np.float32)
        self.time_matrix = np.zeros(
            (layers, heads, head_dim, head_dim), dtype=np.float32
        )
        self.first_value = None

    def copy(self):
        result = copy.copy(self)
        result.channel = self.channel.copy()
        result.time_shift = self.time_shift.copy()
        result.time_matrix = self.time_matrix.copy()
        result.first_value = (
            None if self.first_value is None else self.first_value.copy()
        )
        return result

    def reset(self):
        self.channel.fill(0)
        self.time_shift.fill(0)
        self.time_matrix.fill(0)
        self.first_value = None


class RWKV7Reference:
    def __init__(self, weights):
        self.weights = weights.tensors
        self.config = weights.config
        self.state = RWKV7State(self.config)

    def tensor(self, name):
        try:
            value = self.weights[name].astype(np.float32, copy=False)
            if value.ndim > 1 and np.prod(value.shape[:-1]) == 1:
                return value.reshape(-1)
            return value
        except KeyError as error:
            raise ValueError(f"missing AOT tensor {name}") from error

    def linear(self, value, name):
        return checked_matmul(value, self.tensor(name).T)

    @staticmethod
    def layer_norm(value, weight, bias, epsilon):
        mean = value.mean(axis=-1, keepdims=True)
        variance = ((value - mean) ** 2).mean(axis=-1, keepdims=True)
        return (value - mean) / np.sqrt(variance + epsilon) * weight + bias

    def group_norm(self, value, layer):
        heads = self.config["num_heads"]
        head_dim = self.config["head_dim"]
        weight = self.tensor(f"blk.{layer}.attn.ln_x.weight")
        bias = self.tensor(f"blk.{layer}.attn.ln_x.bias")
        normalized = value.reshape(heads, head_dim)
        normalized = self.layer_norm(
            normalized, weight.reshape(heads, head_dim),
            bias.reshape(heads, head_dim),
            self.config["norm_eps"] * head_dim,
        )
        return normalized.reshape(-1)

    @staticmethod
    def sigmoid(value):
        return np.exp(-np.logaddexp(0, -value))

    @staticmethod
    def normalize(value):
        norm = np.linalg.norm(value, axis=-1, keepdims=True)
        return value / np.maximum(norm, 1e-12)

    @staticmethod
    def wkv_update(matrix, decay, normalized_key, gate_a, value, key):
        anti_update = (
            checked_matmul(
                -normalized_key[:, :, None],
                (normalized_key * gate_a)[:, None, :],
            )
        )
        value_key = checked_matmul(value[:, :, None], key[:, None, :])
        return (
            matrix * decay[:, None, :]
            + checked_matmul(matrix, anti_update.astype(np.float32))
            + value_key.astype(np.float32)
        ).astype(np.float32)

    def attention(self, x, layer, first_value, state):
        prefix = f"blk.{layer}.attn."
        previous = state.time_shift[layer]
        delta = previous - x
        xr = x + delta * self.tensor(prefix + "x_r")
        xw = x + delta * self.tensor(prefix + "x_w")
        xk = x + delta * self.tensor(prefix + "x_k")
        xv = x + delta * self.tensor(prefix + "x_v")
        xa = x + delta * self.tensor(prefix + "x_a")
        xg = x + delta * self.tensor(prefix + "x_g")

        decay_raw = (
            self.tensor(prefix + "w0")
            + checked_matmul(
                np.tanh(checked_matmul(
                    xw, self.tensor(prefix + "w1")
                )),
                self.tensor(prefix + "w2"),
            )
        )
        decay = np.exp(-0.606531 * self.sigmoid(decay_raw))
        receptance = self.linear(xr, prefix + "receptance.weight")
        key = self.linear(xk, prefix + "key.weight")
        value = self.linear(xv, prefix + "value.weight")
        if layer == 0:
            first_value = value
        else:
            value_gate = self.sigmoid(
                self.tensor(prefix + "v0")
                + checked_matmul(
                    checked_matmul(xv, self.tensor(prefix + "v1")),
                    self.tensor(prefix + "v2"),
                )
            )
            value = value + (first_value - value) * value_gate
        gate_a = self.sigmoid(
            self.tensor(prefix + "a0")
            + checked_matmul(
                checked_matmul(xa, self.tensor(prefix + "a1")),
                self.tensor(prefix + "a2"),
            )
        )
        gate_g = checked_matmul(
            self.sigmoid(checked_matmul(xg, self.tensor(prefix + "g1"))),
            self.tensor(prefix + "g2"),
        )

        heads = self.config["num_heads"]
        head_dim = self.config["head_dim"]
        receptance = receptance.reshape(heads, head_dim)
        key = key.reshape(heads, head_dim)
        value = value.reshape(heads, head_dim)
        gate_a = gate_a.reshape(heads, head_dim)
        gate_g = gate_g.reshape(heads, head_dim)
        k_k = self.tensor(prefix + "k_k").reshape(heads, head_dim)
        k_a = self.tensor(prefix + "k_a").reshape(heads, head_dim)
        normalized_key = self.normalize(key * k_k)
        state_key = key * (1 + (gate_a - 1) * k_a)

        matrix = state.time_matrix[layer]
        matrix = self.wkv_update(
            matrix, decay.reshape(heads, head_dim),
            normalized_key, gate_a, value, state_key,
        )
        projected = checked_matmul(
            matrix, receptance[:, :, None]
        ).squeeze(-1)
        mixed = self.group_norm(projected.astype(np.float32), layer)
        rkv = (
            (receptance * state_key * self.tensor(prefix + "r_k")).sum(
                axis=-1, keepdims=True
            )
            * value
        )
        mixed = (
            mixed.reshape(heads, head_dim)
            + rkv
        ) * gate_g
        attention_output = self.linear(
            mixed.reshape(-1), prefix + "output.weight"
        )
        state.time_shift[layer] = x
        state.time_matrix[layer] = matrix
        return attention_output, first_value

    def feed_forward(self, x, layer, state):
        prefix = f"blk.{layer}.ffn."
        normalized = self.layer_norm(
            x,
            self.tensor(f"blk.{layer}.ffn_norm.weight"),
            self.tensor(f"blk.{layer}.ffn_norm.bias"),
            self.config["norm_eps"],
        )
        mixed = normalized + (
            state.channel[layer] - normalized
        ) * self.tensor(prefix + "x_k")
        hidden = np.maximum(
            self.linear(mixed, prefix + "key.weight"), 0
        ) ** 2
        output = self.linear(hidden, prefix + "value.weight")
        state.channel[layer] = normalized
        return x + output

    def step(self, token_id, state=None, trace=None, trace_layer=None):
        if not 0 <= token_id < self.config["vocab_size"]:
            raise ValueError(f"token id out of range: {token_id}")
        state = self.state if state is None else state
        x = self.tensor("token_embd.weight")[token_id].copy()
        first_value = None
        for layer in range(self.config["num_hidden_layers"]):
            if layer == 0:
                x = self.layer_norm(
                    x,
                    self.tensor("blk.0.pre_norm.weight"),
                    self.tensor("blk.0.pre_norm.bias"),
                    self.config["norm_eps"],
                )
            normalized = self.layer_norm(
                x,
                self.tensor(f"blk.{layer}.attn_norm.weight"),
                self.tensor(f"blk.{layer}.attn_norm.bias"),
                self.config["norm_eps"],
            )
            attention_output, first_value = self.attention(
                normalized, layer, first_value, state
            )
            x = x + attention_output
            x = self.feed_forward(x, layer, state)
            if trace is not None and trace_layer in (None, layer):
                trace.append({
                    "layer": layer,
                    "hidden": x.copy(),
                    "state_matrix": state.time_matrix[layer].copy(),
                })
        state.first_value = first_value
        x = self.layer_norm(
            x,
            self.tensor("output_norm.weight"),
            self.tensor("output_norm.bias"),
            self.config["norm_eps"],
        )
        return self.linear(x, "output.weight")

    def generate(self, token_ids, count):
        generated = []
        logits = None
        for token_id in token_ids:
            logits = self.step(token_id)
        for _ in range(count):
            if logits is None:
                raise ValueError("generation needs at least one prompt token")
            token_id = int(np.argmax(logits))
            generated.append(token_id)
            logits = self.step(token_id)
        return generated


def decode_tokens(path, token_ids):
    tokens, _, _ = parse_tokenizer(Path(path).read_bytes())
    return b"".join(tokens[token_id] for token_id in token_ids).decode(
        "utf-8", errors="replace"
    )


def tensor_digest(value):
    contiguous = np.asarray(value, dtype=np.float32, order="C")
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def oracle_event(model, token_id, logits, trace, layer, logit_ids):
    selected = sorted(set(logit_ids + [int(np.argmax(logits))]))
    hidden = trace[0]["hidden"]
    matrix = trace[0]["state_matrix"]
    return {
        "token_id": token_id,
        "argmax": int(np.argmax(logits)),
        "hidden_layer": layer,
        "hidden_values": [float(value) for value in hidden[:8]],
        "hidden_sha256": tensor_digest(hidden),
        "state_matrix_values": [
            float(value) for value in matrix.reshape(-1)[:8]
        ],
        "state_matrix_sha256": tensor_digest(matrix),
        "logits": {
            str(index): float(logits[index])
            for index in selected
        },
        "state_bytes": (
            model.state.channel.nbytes
            + model.state.time_shift.nbytes
            + model.state.time_matrix.nbytes
        ),
    }


def run_reference(model, token_ids, generated_count, capture_layer,
                  logit_ids, capture=False):
    generated = []
    events = []
    logits = None
    total_tokens = len(token_ids) + generated_count
    for position in range(total_tokens):
        if position < len(token_ids):
            token_id = token_ids[position]
        else:
            if logits is None:
                raise ValueError("generation needs at least one prompt token")
            token_id = int(np.argmax(logits))
            generated.append(token_id)
        trace = [] if capture else None
        logits = model.step(token_id, trace=trace, trace_layer=capture_layer)
        if trace is not None:
            events.append(oracle_event(
                model, token_id, logits, trace, capture_layer, logit_ids
            ))
    return logits, generated, events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aot", required=True, type=Path)
    parser.add_argument("--tokenizer-aot", type=Path)
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--token-ids", type=int, nargs="*")
    parser.add_argument("--generate", type=int, default=0)
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--capture-layer", type=int, default=0)
    parser.add_argument("--capture-logit-id", type=int, action="append",
                        default=[])
    parser.add_argument("--oracle-output", type=Path)
    args = parser.parse_args()
    weights = RWKV7Weights(args.aot)
    model = RWKV7Reference(weights)
    if args.reset:
        model.state.reset()
    if args.token_ids:
        token_ids = args.token_ids
    elif args.tokenizer_aot:
        tokens, nodes, children = parse_tokenizer(
            args.tokenizer_aot.read_bytes()
        )
        token_ids = encode(tokens, nodes, children, args.prompt)
    else:
        raise SystemExit("--tokenizer-aot or --token-ids is required")
    logits, generated, events = run_reference(
        model, token_ids, args.generate, args.capture_layer,
        args.capture_logit_id, args.oracle_output is not None,
    )
    output = {
        "prompt_token_ids": token_ids,
        "generated_token_ids": generated,
        "generated_text": (
            decode_tokens(args.tokenizer_aot, generated)
            if args.tokenizer_aot else None
        ),
        "logits_finite": bool(logits is not None and np.isfinite(logits).all()),
        "events": events,
    }
    serialized = json.dumps(output, indent=2, sort_keys=True) + "\n"
    if args.oracle_output:
        args.oracle_output.parent.mkdir(parents=True, exist_ok=True)
        args.oracle_output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
