#!/usr/bin/env python3
"""Convert Granite 4.2 8B to a 50%-cache TransMLA FP16 Moirae AOT."""
from __future__ import annotations

import argparse
import json
import os
import struct
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer


PAGE = 16384
HEADER_SIZE = 32
ENTRY_SIZE = 64
GGML_F32 = 0
GGML_F16 = 1

MODEL = {
    "architectures": ["GraniteForCausalLM"],
    "model_type": "granite",
    "hidden_size": 4096,
    "intermediate_size": 12800,
    "num_hidden_layers": 40,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 100352,
    "attention_bias": False,
    "mlp_bias": False,
    "rms_norm_eps": 1e-5,
    "attention_multiplier": 0.0078125,
    "tie_word_embeddings": False,
}


def align(value):
    return (value + PAGE - 1) & -PAGE


def json_file(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error


def validate_config(config):
    for key, expected in MODEL.items():
        if key == "head_dim":
            continue
        if config.get(key) != expected:
            raise ValueError(
                f"unsupported config: {key}={config.get(key)!r}, "
                f"expected {expected!r}"
            )
    if (
        config["hidden_size"] // config["num_attention_heads"]
        != MODEL["head_dim"]
    ):
        raise ValueError("Granite head dimension is not 128")


def expected_shape(target, rank_k, rank_v, rope_dim):
    hidden = MODEL["hidden_size"]
    layers = MODEL["num_hidden_layers"]
    heads = MODEL["num_attention_heads"]
    head_dim = MODEL["head_dim"]
    mlp = MODEL["intermediate_size"]
    if target in ("token_embd.weight", "output.weight"):
        return (MODEL["vocab_size"], hidden)
    if target == "output_norm.weight":
        return (hidden,)
    prefix, layer, suffix = target.split(".", 2)
    if prefix != "blk" or not layer.isdecimal() or int(layer) >= layers:
        raise ValueError(f"unsupported AOT tensor {target}")
    shapes = {
        "attn_norm.weight": (hidden,),
        "attn_q.weight": (heads * (head_dim + rope_dim), hidden),
        "attn_kv_a.weight": (rank_k + rank_v + rope_dim, hidden),
        "attn_kv_b_k.weight": (heads * head_dim, rank_k),
        "attn_kv_b_v.weight": (heads * head_dim, rank_v),
        "attn_output.weight": (hidden, hidden),
        "ffn_norm.weight": (hidden,),
        "ffn_gate.weight": (mlp, hidden),
        "ffn_up.weight": (mlp, hidden),
        "ffn_down.weight": (hidden, mlp),
    }
    if suffix not in shapes:
        raise ValueError(f"unsupported AOT tensor {target}")
    return shapes[suffix]


def is_matrix(target):
    return target in ("token_embd.weight", "output.weight") or target.endswith(
        (
            "attn_q.weight",
            "attn_kv_a.weight",
            "attn_kv_b_k.weight",
            "attn_kv_b_v.weight",
            "attn_output.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        )
    )


def choose_device(value):
    if value != "auto":
        return torch.device(value)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def calibration_chunks(path, tokenizer, count, max_length):
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError("calibration text is empty")
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_attention_mask=False,
        return_tensors="pt",
    )["input_ids"][0]
    chunks = [
        encoded[index:index + max_length]
        for index in range(0, encoded.numel(), max_length)
        if index + min(max_length, 2) <= encoded.numel()
    ]
    if len(chunks) < count:
        raise ValueError(
            f"calibration text has {len(chunks)} chunks, needs {count}"
        )
    return chunks[:count]


def capture_activations(
    model, chunks, device, covariance_samples
):
    layers = model.model.layers
    inputs = [[] for _ in layers]
    keys = [[] for _ in layers]
    values = [[] for _ in layers]
    hooks = []
    for layer, module in enumerate(layers):
        hooks.append(module.self_attn.q_proj.register_forward_pre_hook(
            lambda _, argument, index=layer: (
                inputs[index].append(argument[0].detach().to(
                    device="cpu", dtype=torch.float32))
                if len(inputs[index]) < covariance_samples
                else None
            )
        ))
        hooks.append(module.self_attn.k_proj.register_forward_hook(
            lambda _, __, output, index=layer:
            keys[index].append(output.detach().to(
                device="cpu", dtype=torch.float32))
        ))
        hooks.append(module.self_attn.v_proj.register_forward_hook(
            lambda _, __, output, index=layer:
            values[index].append(output.detach().to(
                device="cpu", dtype=torch.float32))
        ))
    model.eval()
    try:
        with torch.inference_mode():
            for number, ids in enumerate(chunks, 1):
                print(
                    f"Calibrating Granite K/V activations: "
                    f"{number}/{len(chunks)} ({ids.numel()} tokens)",
                    flush=True,
                )
                model(
                    input_ids=ids.unsqueeze(0).to(device),
                    use_cache=False,
                )
    finally:
        for hook in hooks:
            hook.remove()
    return inputs, keys, values


def rope_basis(key_outputs, kv_heads, head_dim, freqfold, collapse=1):
    matrices = head_dim // 2 // freqfold
    covariance = [None for _ in range(matrices)]
    for key in key_outputs:
        shaped = key.reshape(
            key.shape[0],
            key.shape[1],
            kv_heads,
            2,
            head_dim // 2 // freqfold,
            freqfold // collapse,
            collapse,
        )
        shaped = shaped.permute(
            0, 1, 3, 6, 2, 5, 4
        ).reshape(
            key.shape[0],
            key.shape[1] * 2,
            kv_heads * freqfold,
            head_dim // 2 // freqfold,
        )
        for frequency in range(matrices):
            samples = shaped[..., frequency].reshape(
                -1, kv_heads * freqfold
            ).double()
            gram = samples.mT @ samples
            covariance[frequency] = (
                gram if covariance[frequency] is None
                else covariance[frequency] + gram
            )
    eigenvectors = []
    for gram in covariance:
        damp = 0.01 * torch.mean(torch.diag(gram))
        gram = gram + torch.eye(
            gram.shape[0], dtype=gram.dtype
        ) * damp
        _, vectors = torch.linalg.eigh(gram)
        eigenvectors.append(vectors.flip(1))
    basis = torch.stack(eigenvectors + eigenvectors).float()
    return basis


def rotate_k_weight(weight, basis, kv_heads, head_dim, freqfold, collapse=1):
    transformed = weight.float().reshape(
        kv_heads,
        head_dim // freqfold,
        freqfold // collapse,
        collapse,
        -1,
    )
    transformed = transformed.permute(
        3, 0, 2, 1, 4
    ).reshape(
        kv_heads * freqfold,
        head_dim // freqfold,
        -1,
    )
    transformed = torch.einsum(
        "dhc,hdD->cdD", basis, transformed
    )
    return transformed.reshape(
        collapse,
        kv_heads,
        freqfold // collapse,
        2,
        head_dim // freqfold // 2,
        -1,
    ).permute(
        0, 1, 4, 2, 3, 5
    ).reshape(kv_heads, head_dim, -1).reshape_as(weight)


def rotate_k_up(
    weight, basis, heads, kv_heads, head_dim, freqfold, collapse=1
):
    transformed = weight.float().reshape(
        -1,
        kv_heads,
        head_dim // freqfold,
        freqfold // collapse,
        collapse,
    )
    transformed = transformed.permute(
        0, 4, 1, 3, 2
    ).reshape(
        -1,
        kv_heads * freqfold,
        head_dim // freqfold,
    )
    transformed = torch.einsum(
        "dhc,Dhd->Dcd", basis, transformed
    )
    return transformed.reshape(
        -1,
        collapse,
        kv_heads,
        freqfold // collapse,
        2,
        head_dim // freqfold // 2,
    ).permute(
        0, 1, 2, 5, 3, 4
    ).reshape_as(weight)


def repeated_k_up(heads, kv_heads, head_dim):
    identity = torch.eye(kv_heads * head_dim, dtype=torch.float32)
    identity = identity.reshape(kv_heads, head_dim, -1)
    return torch.stack(
        [identity] * (heads // kv_heads), dim=1
    ).reshape(heads * head_dim, kv_heads * head_dim)


def pca_basis(samples, rank, exact):
    matrix = samples.reshape(-1, samples.shape[-1]).double()
    torch.manual_seed(0)
    if exact:
        gram = matrix.mT @ matrix
        gram += torch.eye(gram.shape[0], dtype=gram.dtype) * (
            0.01 * torch.diag(gram).mean()
        )
        _, basis = torch.linalg.eigh(gram)
        basis = basis.flip(1)[:, :rank]
    else:
        _, _, basis = torch.pca_lowrank(
            matrix, q=rank, center=False, niter=2
        )
    return basis.float()


def activation_spectrum(samples):
    matrix = samples.reshape(-1, samples.shape[-1]).double()
    gram = matrix.mT @ matrix
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    eigenvalues = eigenvalues.flip(0)
    eigenvectors = eigenvectors.flip(1)
    return eigenvalues.clamp_min(0).float(), eigenvectors.float()


def allocate_ranks(
    spectra, average_rank, minimum_rank, maximum_rank
):
    ranks = [minimum_rank] * len(spectra)
    budget = average_rank * len(spectra)
    remaining = budget - sum(ranks)
    if remaining < 0:
        raise ValueError(
            "minimum rank exceeds the requested average rank"
        )
    energies = [
        values.square() / values.square().sum().clamp_min(1e-12)
        for values in spectra
    ]
    for _ in range(remaining):
        best = -1
        best_priority = -1.0
        for index, rank in enumerate(ranks):
            if rank >= maximum_rank or rank >= len(energies[index]):
                continue
            tail = energies[index][rank:].sum()
            priority = float(
                energies[index][rank] /
                tail.clamp_min(1e-12)
            )
            if priority > best_priority:
                best = index
                best_priority = priority
        if best < 0:
            raise ValueError(
                "rank budget cannot be distributed within the maxima"
            )
        ranks[best] += 1
    return ranks


def care_factors(
    inputs, outputs, basis, rank, ridge
):
    x = torch.cat(
        [item.reshape(-1, item.shape[-1]) for item in inputs],
        dim=0,
    ).float()
    y = torch.cat(
        [item.reshape(-1, item.shape[-1]) for item in outputs],
        dim=0,
    ).float()
    if x.shape[0] != y.shape[0]:
        raise ValueError(
            "CARE activation input and output lengths differ"
        )
    basis = basis[:, :rank].float()
    target = y @ basis
    gram = x @ x.mT
    damping = ridge * gram.diag().mean()
    gram = gram + torch.eye(
        gram.shape[0], dtype=gram.dtype
    ) * damping
    coefficients = torch.linalg.solve(
        gram, target
    )
    down = x.mT @ coefficients
    reconstruction = x @ down @ basis.mT
    error = float(
        (reconstruction - y).pow(2).sum() /
        y.pow(2).sum().clamp_min(1e-12)
    )
    return down, basis.mT, error


def flatten_activations(items):
    return torch.cat(
        [item.reshape(-1, item.shape[-1]) for item in items], dim=0
    )


def convert_layer(
    q_weight,
    k_weight,
    v_weight,
    key_outputs,
    value_outputs,
    heads,
    kv_heads,
    head_dim,
    rank,
    rope_dim,
    freqfold,
    exact_pca,
):
    hidden = q_weight.shape[1]
    latent = kv_heads * head_dim
    collapse = head_dim // rope_dim
    if collapse < 1 or head_dim % rope_dim:
        raise ValueError("rope dimension must divide Granite head dimension")
    if freqfold % collapse:
        raise ValueError("freqfold must be divisible by collapse")

    basis_rope = rope_basis(
        key_outputs, kv_heads, head_dim, freqfold, collapse
    )
    rotated_k = rotate_k_weight(
        k_weight, basis_rope, kv_heads, head_dim, freqfold, collapse
    )
    rotation = rotate_k_weight(
        torch.eye(latent), basis_rope,
        kv_heads, head_dim, freqfold, collapse,
    )
    k_up = repeated_k_up(heads, kv_heads, head_dim)
    rotated_k_up = rotate_k_up(
        k_up, basis_rope, heads, kv_heads,
        head_dim, freqfold, collapse,
    )

    key = flatten_activations(key_outputs)
    value = flatten_activations(value_outputs)
    rotated_key = key @ rotation.mT
    k_nope = rotated_key[:, rope_dim:]
    v_norm = value.float().norm(dim=1).mean()
    k_norm = k_nope.norm(dim=1).mean()
    if not torch.isfinite(k_norm) or not torch.isfinite(v_norm) or v_norm == 0:
        raise ValueError("invalid Granite K/V calibration norms")
    balance = (k_norm / v_norm).item()
    joint = torch.cat([k_nope / balance, value], dim=-1)
    basis_kv = pca_basis(joint, rank, exact_pca)

    balanced_weights = torch.cat(
        [rotated_k[rope_dim:] / balance, v_weight.float()], dim=0
    )
    kv_a_nope = basis_kv.mT @ balanced_weights
    kv_a = torch.cat(
        [kv_a_nope, rotated_k[:rope_dim]], dim=0
    )

    k_up = rotated_k_up.reshape(
        heads, head_dim, latent
    )
    k_up_nope = k_up[:, :, rope_dim:] * balance
    v_up = repeated_k_up(
        heads, kv_heads, head_dim
    ).to(k_up).reshape(heads, head_dim, latent)
    k_branch = torch.cat(
        [
            k_up_nope,
            torch.zeros_like(v_up),
        ],
        dim=-1,
    )
    v_branch = torch.cat(
        [
            torch.zeros_like(k_up_nope),
            v_up,
        ],
        dim=-1,
    )
    kv_b_uncompressed = torch.cat(
        [k_branch, v_branch], dim=1
    ).reshape(heads * head_dim * 2, -1)
    kv_b = kv_b_uncompressed @ basis_kv

    q = q_weight.float().reshape(heads, head_dim, hidden)
    k_rope_up = k_up[:, :, :rope_dim]
    q_rope = torch.einsum(
        "hdD,hdR->hRD", q, k_rope_up
    )
    q_mla = torch.cat([q, q_rope], dim=1).reshape(
        heads * (head_dim + rope_dim), hidden
    )
    retained = float(
        (joint @ basis_kv).pow(2).sum() /
        joint.pow(2).sum()
    )
    return q_mla, kv_a, kv_b, {
        "balance": balance,
        "joint_retained_energy": retained,
    }


def prepare_care_layer(
    q_weight,
    k_weight,
    v_weight,
    key_outputs,
    value_outputs,
    heads,
    kv_heads,
    head_dim,
    rope_dim,
    freqfold,
):
    hidden = q_weight.shape[1]
    latent = kv_heads * head_dim
    collapse = head_dim // rope_dim
    basis_rope = rope_basis(
        key_outputs, kv_heads, head_dim, freqfold, collapse
    )
    rotated_k = rotate_k_weight(
        k_weight, basis_rope, kv_heads, head_dim,
        freqfold, collapse
    )
    rotation = rotate_k_weight(
        torch.eye(latent), basis_rope,
        kv_heads, head_dim, freqfold, collapse
    )
    k_up = rotate_k_up(
        repeated_k_up(heads, kv_heads, head_dim),
        basis_rope,
        heads,
        kv_heads,
        head_dim,
        freqfold,
        collapse,
    ).reshape(heads, head_dim, latent)
    key = flatten_activations(key_outputs)
    value = flatten_activations(value_outputs)
    rotated_key = key @ rotation.mT
    k_nope = rotated_key[:, rope_dim:]
    k_eigenvalues, k_vectors = activation_spectrum(k_nope)
    v_eigenvalues, v_vectors = activation_spectrum(value)
    q = q_weight.float().reshape(heads, head_dim, hidden)
    q_rope = torch.einsum(
        "hdD,hdR->hRD",
        q,
        k_up[:, :, :rope_dim],
    )
    q_mla = torch.cat([q, q_rope], dim=1).reshape(
        heads * (head_dim + rope_dim), hidden
    )
    return {
        "q": q_mla,
        "rotated_k": rotated_k,
        "v_weight": v_weight,
        "k_up_nope": k_up[:, :, rope_dim:].reshape(
            heads * head_dim, latent - rope_dim
        ),
        "v_up": repeated_k_up(
            heads, kv_heads, head_dim
        ).reshape(heads * head_dim, latent),
        "k_nope": k_nope,
        "value": value,
        "k_vectors": k_vectors,
        "v_vectors": v_vectors,
        "k_singular_values": k_eigenvalues.sqrt(),
        "v_singular_values": v_eigenvalues.sqrt(),
    }


def convert_care_layer(
    prepared,
    inputs,
    rank_k,
    rank_v,
    ridge,
):
    selected_inputs = [
        item.reshape(-1, item.shape[-1]) for item in inputs
    ]
    k_down, k_up, k_error = care_factors(
        selected_inputs,
        [
            prepared["k_nope"][
                offset:offset + item.reshape(-1, item.shape[-1]).shape[0]
            ]
            for item, offset in zip(
                inputs,
                [
                    sum(
                        part.reshape(
                            -1, part.shape[-1]
                        ).shape[0]
                        for part in inputs[:index]
                    )
                    for index in range(len(inputs))
                ],
            )
        ],
        prepared["k_vectors"],
        rank_k,
        ridge,
    )
    v_down, v_up, v_error = care_factors(
        selected_inputs,
        [
            prepared["value"][
                offset:offset + item.reshape(-1, item.shape[-1]).shape[0]
            ]
            for item, offset in zip(
                inputs,
                [
                    sum(
                        part.reshape(
                            -1, part.shape[-1]
                        ).shape[0]
                        for part in inputs[:index]
                    )
                    for index in range(len(inputs))
                ],
            )
        ],
        prepared["v_vectors"],
        rank_v,
        ridge,
    )
    rope_weights = prepared["rotated_k"][
        : prepared["rotated_k"].shape[0] - (
            prepared["k_nope"].shape[1]
        )
    ]
    kv_a = torch.cat(
        [
            k_down.mT,
            v_down.mT,
            rope_weights,
        ],
        dim=0,
    )
    kv_b_k = prepared["k_up_nope"] @ k_up.mT
    kv_b_v = prepared["v_up"] @ v_up.mT
    return prepared["q"], kv_a, kv_b_k, kv_b_v, {
        "k_activation_error": k_error,
        "v_activation_error": v_error,
        "rank_k": rank_k,
        "rank_v": rank_v,
    }


def project_care_layer(prepared, rank_k, rank_v, int8_cache):
    def factors(weight, outputs, vectors, expand, rank):
        if not 0 < rank <= vectors.shape[1]:
            raise ValueError("CARE rank exceeds the projection width")
        basis = vectors[:, :rank]
        down = basis.mT @ weight.float()
        up = expand @ basis
        codes = outputs @ basis
        if int8_cache:
            # Fold reciprocal scales into A and scales into B. Inference only
            # rounds/clamps the latent; there is no per-token scale table.
            scale = codes.abs().amax(dim=0) / 127
            if not torch.isfinite(scale).all() or (scale <= 0).any():
                raise ValueError("invalid CARE INT8 calibration range")
            down /= scale[:, None]
            up *= scale
            codes = (codes / scale).round().clamp(-127, 127) * scale
        residual = outputs - codes @ basis.mT
        error = residual.square().sum() / outputs.square().sum()
        if not torch.isfinite(error):
            raise ValueError("invalid CARE reconstruction error")
        return down.half(), up.half(), float(error)

    rope_dim = prepared["rotated_k"].shape[0] - prepared["k_nope"].shape[1]
    k, b_k, k_error = factors(
        prepared["rotated_k"][rope_dim:], prepared["k_nope"],
        prepared["k_vectors"], prepared["k_up_nope"], rank_k,
    )
    v, b_v, v_error = factors(
        prepared["v_weight"], prepared["value"],
        prepared["v_vectors"], prepared["v_up"], rank_v,
    )
    a = torch.cat([k, v, prepared["rotated_k"][:rope_dim].half()])
    return prepared["q"], a, b_k, b_v, {
        "k_activation_error": k_error,
        "v_activation_error": v_error,
        "rank_k": rank_k,
        "rank_v": rank_v,
        "latent_dtype": "int8" if int8_cache else "fp16",
        "cache_bytes_per_token": (rank_k + rank_v) * (1 if int8_cache else 2) + 2 * rope_dim,
    }


def allocate_care_ranks(prepared, average_rank, layer_budget=896):
    minimum = 256
    ranks = [[minimum, minimum] for _ in prepared]
    total = average_rank * 2 * len(prepared)
    remaining = total - sum(sum(pair) for pair in ranks)
    if remaining < 0:
        raise ValueError(
            "CARE minimum ranks exceed the requested average"
        )
    spectra = []
    for item in prepared:
        spectra.append([
            item["k_singular_values"].square(),
            item["v_singular_values"].square(),
        ])
        for values in spectra[-1]:
            values /= values.sum().clamp_min(1e-12)
    while remaining:
        selected = None
        selected_priority = -1.0
        for layer, pair in enumerate(ranks):
            for kind, maximum in ((0, 896), (1, 1024)):
                rank = pair[kind]
                if (
                    rank >= maximum or
                    rank >= len(spectra[layer][kind]) or
                    pair[0] + pair[1] >= layer_budget
                ):
                    continue
                priority = float(spectra[layer][kind][rank])
                if priority > selected_priority:
                    selected = (layer, kind)
                    selected_priority = priority
        if selected is None:
            raise ValueError(
                "CARE rank budget cannot be distributed"
            )
        ranks[selected[0]][selected[1]] += 1
        remaining -= 1
    return [tuple(pair) for pair in ranks]


class SourceTensors:
    def __init__(self, input_dir):
        index = json_file(
            input_dir / "model.safetensors.index.json"
        ).get("weight_map")
        if not isinstance(index, dict):
            raise ValueError("checkpoint has no Safetensors weight map")
        self.input_dir = input_dir
        self.index = index
        self.opened = {}

    def get(self, name):
        shard = self.index.get(name)
        if not shard:
            raise ValueError(f"checkpoint is missing {name}")
        handle = self.opened.get(shard)
        if handle is None:
            handle = safe_open(
                self.input_dir / shard,
                framework="pt",
                device="cpu",
            )
            self.opened[shard] = handle
        return handle.get_tensor(name)

    def close(self):
        self.opened.clear()


def build_transformed(
    source, inputs, keys, values, rank, rope_dim,
    freqfold, exact_pca, adaptive_ranks, ridge, improved_care_e=None
):
    transformed = {}
    stats = []
    heads = MODEL["num_attention_heads"]
    kv_heads = MODEL["num_key_value_heads"]
    head_dim = MODEL["head_dim"]
    prepared = []
    for layer in range(MODEL["num_hidden_layers"]):
        prefix = f"model.layers.{layer}.self_attn."
        prepared.append(prepare_care_layer(
            source.get(prefix + "q_proj.weight"),
            source.get(prefix + "k_proj.weight"),
            source.get(prefix + "v_proj.weight"),
            keys[layer],
            values[layer],
            heads,
            kv_heads,
            head_dim,
            rope_dim,
            freqfold,
        ))
    ranks = (
        allocate_care_ranks(prepared, rank // 2, layer_budget=rank if improved_care_e else 896)
        if adaptive_ranks or improved_care_e
        else [(rank // 2, rank // 2)] * len(prepared)
    )
    for layer, (rank_k, rank_v) in enumerate(ranks):
        if improved_care_e:
            q, a, b_k, b_v, result = project_care_layer(
                prepared[layer], rank_k, rank_v, improved_care_e == "int8"
            )
        else:
            q, a, b_k, b_v, result = convert_care_layer(
                prepared[layer], inputs[layer], rank_k, rank_v, ridge
            )
        transformed[(layer, "attn_q.weight")] = q
        transformed[(layer, "attn_kv_a.weight")] = a
        transformed[(layer, "attn_kv_b_k.weight")] = b_k
        transformed[(layer, "attn_kv_b_v.weight")] = b_v
        stats.append({"layer": layer, **result})
        del q, a, b_k, b_v
        print(f"Converted attention layer {layer + 1}/40", flush=True)
    return transformed, stats, ranks


def output_entries(ranks, rope_dim):
    entries = []
    for target in (
        "token_embd.weight",
        "output_norm.weight",
        "output.weight",
    ):
        entries.append((target, expected_shape(
            target, 0, 0, rope_dim
        )))
    for layer in range(MODEL["num_hidden_layers"]):
        rank_k, rank_v = ranks[layer]
        for suffix in (
            "attn_norm.weight",
            "attn_q.weight",
            "attn_kv_a.weight",
            "attn_kv_b_k.weight",
            "attn_kv_b_v.weight",
            "attn_output.weight",
            "ffn_norm.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ):
            target = f"blk.{layer}.{suffix}"
            entries.append((
                target,
                expected_shape(
                    target, rank_k, rank_v, rope_dim
                ),
            ))
    return sorted(entries)


def source_for_target(target):
    if target == "token_embd.weight":
        return "model.embed_tokens.weight"
    if target == "output_norm.weight":
        return "model.norm.weight"
    if target == "output.weight":
        return "lm_head.weight"
    prefix, layer, suffix = target.split(".", 2)
    if prefix != "blk":
        raise ValueError(f"unsupported target {target}")
    mapping = {
        "attn_norm.weight": "input_layernorm.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "ffn_norm.weight": "post_attention_layernorm.weight",
        "ffn_gate.weight": "mlp.gate_proj.weight",
        "ffn_up.weight": "mlp.up_proj.weight",
        "ffn_down.weight": "mlp.down_proj.weight",
    }
    return f"model.layers.{layer}.{mapping[suffix]}"


def target_tensor(target, source, transformed):
    if target.endswith((
        "attn_q.weight",
        "attn_kv_a.weight",
        "attn_kv_b_k.weight",
        "attn_kv_b_v.weight",
    )):
        _, layer, suffix = target.split(".", 2)
        return transformed[(int(layer), suffix)]
    return source.get(source_for_target(target))


def write_aot(
    output, source, transformed, ranks, rope_dim
):
    entries = output_entries(ranks, rope_dim)
    metadata = []
    offset = align(HEADER_SIZE + ENTRY_SIZE * len(entries))
    for target, shape in entries:
        elements = int(np.prod(shape))
        matrix = is_matrix(target)
        kind = GGML_F16 if matrix else GGML_F32
        size = elements * (2 if matrix else 4)
        metadata.append({
            "target": target,
            "shape": shape,
            "type": kind,
            "offset": offset,
            "size": size,
        })
        offset = align(offset + size)
    temporary = output.with_name(
        f"{output.name}.tmp.{os.getpid()}"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with temporary.open("wb") as stream:
            stream.write(struct.pack(
                "<4sIIIQQ", b"AOTW", 1, len(metadata), 0,
                offset, 0
            ))
            for entry in metadata:
                name = entry["target"].encode("ascii")
                if len(name) >= 40:
                    raise ValueError(
                        f"AOT tensor name is too long: {entry['target']}"
                    )
                stream.write(struct.pack(
                    "<40sIIQQ",
                    name.ljust(40, b"\0"),
                    entry["type"],
                    0,
                    entry["offset"],
                    entry["size"],
                ))
            position = stream.tell()
            for number, entry in enumerate(metadata, 1):
                stream.write(
                    b"\0" * (entry["offset"] - position)
                )
                tensor = target_tensor(
                    entry["target"], source, transformed
                )
                array = tensor.detach().to(
                    device="cpu", dtype=torch.float32
                ).numpy()
                if tuple(array.shape) != entry["shape"]:
                    raise ValueError(
                        f"{entry['target']} shape {array.shape}, "
                        f"expected {entry['shape']}"
                    )
                if not np.isfinite(array).all():
                    raise ValueError(
                        f"{entry['target']} contains non-finite values"
                    )
                encoded = array.astype(
                    "<f2" if entry["type"] == GGML_F16 else "<f4"
                ).tobytes()
                if len(encoded) != entry["size"]:
                    raise ValueError(
                        f"{entry['target']} encoded to "
                        f"{len(encoded)}, expected {entry['size']}"
                    )
                stream.write(encoded)
                position = stream.tell()
                del tensor, array, encoded
                print(
                    f"Writing AOT {number}/{len(metadata)}: "
                    f"{entry['target']}",
                    flush=True,
                )
            stream.write(b"\0" * (offset - position))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def convert(arguments):
    improved = arguments.improved_care_e
    latent_bytes = 1 if improved == "int8" else 2
    rank = arguments.kv_rank if arguments.kv_rank is not None else 1792 // latent_bytes
    rope_dim = arguments.rope_dim
    if rank <= 0:
        raise ValueError("kv-rank must be positive")
    if improved and rope_dim != MODEL["head_dim"]:
        raise ValueError("improved CARE-E requires 128 FP16 RoPE values")
    if rank * latent_bytes + 2 * rope_dim != 2048:
        raise ValueError(
            "latents plus FP16 RoPE must occupy 2048 bytes for 50% Granite cache"
        )
    if rope_dim <= 0 or rope_dim % 2 or rope_dim > MODEL["head_dim"]:
        raise ValueError("rope-dim must be an even head dimension")
    if (
        arguments.freqfold <= 0 or
        MODEL["head_dim"] % arguments.freqfold
    ):
        raise ValueError("freqfold must evenly divide Granite head dimension")
    if improved and (
        arguments.care_covariance_samples is not None or
        arguments.care_ridge is not None or arguments.exact_pca
    ):
        raise ValueError("improved CARE-E uses projection, not ridge or joint PCA")
    covariance_samples = arguments.care_covariance_samples
    if covariance_samples is None:
        covariance_samples = 0 if improved else 2
    ridge = 0.01 if arguments.care_ridge is None else arguments.care_ridge
    if (
        arguments.calibration_samples <= 0 or
        arguments.calibration_length <= 0 or
        (not improved and covariance_samples <= 0)
    ):
        raise ValueError(
            "calibration samples and length must be positive"
        )
    if covariance_samples > arguments.calibration_samples:
        raise ValueError(
            "CARE covariance samples cannot exceed calibration samples"
        )
    if ridge <= 0:
        raise ValueError("CARE ridge must be positive")
    validate_config(json_file(arguments.input_dir / "config.json"))
    tokenizer = AutoTokenizer.from_pretrained(
        arguments.input_dir,
        local_files_only=True,
        trust_remote_code=False,
    )
    chunks = calibration_chunks(
        arguments.calibration_file,
        tokenizer,
        arguments.calibration_samples,
        arguments.calibration_length,
    )
    device = choose_device(arguments.device)
    print(f"Loading Granite 4.2 8B on {device}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        arguments.input_dir,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.float16 if improved else torch.bfloat16,
        **({"attn_implementation": "eager"} if improved else {}),
    ).to(device)
    inputs, keys, values = capture_activations(
        model,
        chunks,
        device,
        covariance_samples,
    )
    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    source = SourceTensors(arguments.input_dir)
    try:
        transformed, stats, ranks = build_transformed(
            source,
            inputs,
            keys,
            values,
            rank,
            rope_dim,
            arguments.freqfold,
            arguments.exact_pca,
            arguments.care_adaptive_ranks,
            ridge,
            improved,
        )
        write_aot(
            arguments.output, source, transformed, ranks, rope_dim
        )
    finally:
        source.close()
    if arguments.stats:
        arguments.stats.parent.mkdir(parents=True, exist_ok=True)
        arguments.stats.write_text(
            json.dumps(stats, indent=2) + "\n",
            encoding="utf-8",
        )
    print(
        f"Converted Granite 4.2 8B TransMLA: "
        f"{rank} {improved or 'fp16'} latents + {rope_dim} fp16 RoPE, "
        "2048 bytes/layer/token (50% of original).",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--calibration-file", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--kv-rank", type=int, help="896 for FP16 or 1792 for INT8")
    parser.add_argument("--rope-dim", type=int, default=128)
    parser.add_argument("--freqfold", type=int, default=4)
    parser.add_argument("--calibration-samples", type=int, default=16)
    parser.add_argument("--calibration-length", type=int, default=256)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--exact-pca",
        action="store_true",
        help="use exact 1,920-dimensional covariance eigensolve",
    )
    parser.add_argument(
        "--care-adaptive-ranks",
        action="store_true",
        help="allocate K and V ranks by marginal spectral energy",
    )
    parser.add_argument(
        "--improved-care-e", choices=("fp16", "int8"),
        help="project original weights onto adaptive CARE bases; choose latent cache precision",
    )
    parser.add_argument(
        "--care-covariance-samples",
        type=int,
        help="calibration chunks retained for CARE ridge solves (default: 2)",
    )
    parser.add_argument(
        "--care-ridge",
        type=float,
        help="ridge factor relative to mean input covariance diagonal (default: 0.01)",
    )
    arguments = parser.parse_args()
    try:
        convert(arguments)
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"Conversion failed: {error}") from error


if __name__ == "__main__":
    main()
