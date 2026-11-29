#!/usr/bin/env python3
"""A float32 NumPy forward pass of a Qwen3.5-architecture model, read from Moirae AOT weights.

This is the specification the Metal engine is checked against: it computes every layer from the tensors
convert_safetensors_aot.py writes (so it also proves that file), in the simplest form. It is slow
and meant for small models and short prompts.

    python3 reference.py --weights model.aot --config config.json --tokens 1,2,3
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen_export"))
import convert_safetensors_aot as convert  # noqa: E402
import q8_0  # noqa: E402


def load_weights(path, dims, only=None):
    """Tensors of an AOT file as float32, shaped as the converter's targets are.

    `only`, a predicate on tensor names, limits what is read (the file is mapped, not loaded).
    """
    data = np.memmap(path, dtype="u1", mode="r")
    magic, version, count, _, _, _ = struct.unpack_from("<4sIIIQQ", data, 0)
    if magic != b"AOTW" or version != 1:
        raise ValueError("not a Moirae AOT weights file")
    shapes = {target.name: target.shape for target in convert.build_targets(dims, None)}
    weights = {}
    for index in range(count):
        name, kind, _, offset, size = struct.unpack_from("<40sIIQQ", data, convert.HEADER_SIZE + index * convert.TENSOR_ENTRY_SIZE)
        name = name.rstrip(b"\0").decode("ascii")
        if only is not None and not only(name):
            continue
        raw = bytes(data[offset:offset + size])
        if kind == convert.GGML_TYPE_F32:
            values = np.frombuffer(raw, dtype="<f4")
        elif kind == convert.GGML_TYPE_F16:
            values = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        elif kind == q8_0.GGML_TYPE_Q8_0:
            values = q8_0.dequantize(raw)
        else:
            raise ValueError(f"{name} has unsupported type {kind}")
        weights[name] = values.astype(np.float32).reshape(shapes[name])
    return weights


def rmsnorm(x, weight, eps):
    return x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * weight


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.logaddexp(x, 0.0)


def rope_partial(h, positions, rotary, theta):
    """Rotates the first `rotary` values of each head [tokens, heads, head_dim] by the position's angle.

    The pairs are (i, i + rotary / 2), as in Hugging Face's rotate_half; the rest of the head is unchanged.
    """
    inverse = 1.0 / theta ** (np.arange(0, rotary, 2) / rotary)
    angles = np.asarray(positions)[:, None] * inverse[None, :]
    cos, sin = np.cos(angles)[:, None, :], np.sin(angles)[:, None, :]
    half = rotary // 2
    first, second = h[..., :half], h[..., half:rotary]
    return np.concatenate([first * cos - second * sin, second * cos + first * sin, h[..., rotary:]], axis=-1)


def attend(query, keys, values, gate, first_position):
    """Causal grouped-query attention of queries [tokens, heads, d] at positions first_position... over
    the cache keys, values [positions, kv_heads, d] (which holds every position up to the last query);
    each output is multiplied by sigmoid(gate) [tokens, heads, d]."""
    tokens, heads, head_dim = query.shape
    group = heads // keys.shape[1]
    scores = np.einsum("thd,shd->hts", query, np.repeat(keys, group, axis=1)) / np.sqrt(head_dim)
    allowed = np.arange(len(keys))[None, :] <= (first_position + np.arange(tokens))[:, None]
    scores = np.where(allowed[None], scores, -np.inf)
    scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
    scores /= scores.sum(axis=-1, keepdims=True)
    return np.einsum("hts,shd->thd", scores, np.repeat(values, group, axis=1)) * sigmoid(gate)


def full_attention(x, w, layer, dims):
    tokens = len(x)
    n = f"blk.{layer}."
    query = (x @ w[n + "attn_q.weight"].T).reshape(tokens, dims.heads, dims.head_dim)
    gate = (x @ w[n + "attn_gate.weight"].T).reshape(tokens, dims.heads, dims.head_dim)
    key = (x @ w[n + "attn_k.weight"].T).reshape(tokens, dims.kv_heads, dims.head_dim)
    value = (x @ w[n + "attn_v.weight"].T).reshape(tokens, dims.kv_heads, dims.head_dim)
    query = rmsnorm(query, w[n + "attn_q_norm.weight"], dims.rms_eps)
    key = rmsnorm(key, w[n + "attn_k_norm.weight"], dims.rms_eps)
    rotary = int(dims.head_dim * dims.rotary)
    positions = np.arange(tokens)
    query = rope_partial(query, positions, rotary, dims.rope_theta)
    key = rope_partial(key, positions, rotary, dims.rope_theta)
    mixed = attend(query, key, value, gate, 0)
    return mixed.reshape(tokens, -1) @ w[n + "attn_output.weight"].T


def causal_conv_silu(x, kernel, state=None):
    """Depthwise causal convolution of x [tokens, channels] by kernel [channels, taps], then SiLU.

    `state` holds the previous taps - 1 inputs [taps - 1, channels] (zeros at the start of a sequence);
    returns the output and the state for the next call.
    """
    taps = kernel.shape[1]
    if state is None:
        state = np.zeros((taps - 1, x.shape[1]), np.float32)
    padded = np.concatenate([state, x])
    out = silu(sum(kernel[:, k][None, :] * padded[k:k + len(x)] for k in range(taps)))
    return out, padded[len(x):].copy()


def delta_rule(query, key, value, decay, beta, state=None):
    """The gated delta rule over tokens; the heads' inputs come after the convolution.

    query, key [tokens, k_heads, k_dim] and value [tokens, v_heads, v_dim] are unnormalized; decay and beta
    [tokens, v_heads] are log g and the sigmoid already applied. State is [v_heads, k_dim, v_dim].
    Returns the output [tokens, v_heads, v_dim] and the new state.
    """
    tokens, v_heads, v_dim = value.shape
    k_dim = key.shape[-1]

    def l2(h):
        return h / np.sqrt(np.sum(h * h, axis=-1, keepdims=True) + 1e-6)

    repeat = v_heads // key.shape[1]
    query = np.repeat(l2(query), repeat, axis=1) / np.sqrt(k_dim)
    key = np.repeat(l2(key), repeat, axis=1)
    state = np.zeros((v_heads, k_dim, v_dim), np.float32) if state is None else state.copy()
    out = np.zeros((tokens, v_heads, v_dim), np.float32)
    for t in range(tokens):
        state *= np.exp(decay[t])[:, None, None]
        memory = np.einsum("hkv,hk->hv", state, key[t])
        delta = (value[t] - memory) * beta[t][:, None]
        state += np.einsum("hk,hv->hkv", key[t], delta)
        out[t] = np.einsum("hkv,hk->hv", state, query[t])
    return out, state


def gated_rms_norm(out, z, weight, eps):
    """RMSNorm over each head's values, scaled by the weight and by SiLU of the gate z."""
    return rmsnorm(out, weight, eps) * silu(z)


def delta_net(x, w, layer, dims):
    tokens = len(x)
    n = f"blk.{layer}."
    mixed = x @ w[n + "ssm_qkv.weight"].T
    z = (x @ w[n + "ssm_z.weight"].T).reshape(tokens, dims.v_heads, dims.v_dim)
    beta = sigmoid(x @ w[n + "ssm_beta.weight"].T)
    decay = w[n + "ssm_decay"] * softplus(x @ w[n + "ssm_alpha.weight"].T + w[n + "ssm_dt_bias"])
    mixed, _ = causal_conv_silu(mixed, w[n + "ssm_conv1d.weight"])
    query = mixed[:, :dims.key_total].reshape(tokens, dims.k_heads, dims.k_dim)
    key = mixed[:, dims.key_total:2 * dims.key_total].reshape(tokens, dims.k_heads, dims.k_dim)
    value = mixed[:, 2 * dims.key_total:].reshape(tokens, dims.v_heads, dims.v_dim)
    out, _ = delta_rule(query, key, value, decay, beta)
    out = gated_rms_norm(out, z, w[n + "ssm_norm.weight"], dims.rms_eps)
    return out.reshape(tokens, -1) @ w[n + "ssm_out.weight"].T


def forward(tokens, weights, dims):
    """Logits [len(tokens), vocab] of a prompt."""
    x = weights["token_embd.weight"][np.asarray(tokens)]
    for layer, kind in enumerate(dims.layer_types):
        n = f"blk.{layer}."
        h = rmsnorm(x, weights[n + "attn_norm.weight"], dims.rms_eps)
        mix = full_attention if kind == convert.FULL else delta_net
        x = x + mix(h, weights, layer, dims)
        h = rmsnorm(x, weights[n + "ffn_norm.weight"], dims.rms_eps)
        x = x + (silu(h @ weights[n + "ffn_gate.weight"].T) * (h @ weights[n + "ffn_up.weight"].T)) \
            @ weights[n + "ffn_down.weight"].T
    return rmsnorm(x, weights["output_norm.weight"], dims.rms_eps) @ weights["output.weight"].T


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--tokens", required=True, help="comma-separated token IDs")
    args = parser.parse_args()
    dims = convert.Dimensions(json.loads(args.config.read_text()))
    logits = forward([int(t) for t in args.tokens.split(",")], load_weights(args.weights, dims), dims)
    print(json.dumps({"argmax": [int(i) for i in logits.argmax(axis=-1)]}))


if __name__ == "__main__":
    main()
