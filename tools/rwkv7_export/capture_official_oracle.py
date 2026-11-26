#!/usr/bin/env python3
"""Capture the pinned official eager RWKV runtime as a Phase 2 oracle."""

import argparse
import json
from pathlib import Path
import sys
import types

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_tokenizer_aot import encode, parse_tokenizer  # noqa: E402
from reference import RWKV7Weights, tensor_digest  # noqa: E402


def unavailable(*_args, **_kwargs):
    raise RuntimeError("TileLang backend is unavailable in the eager oracle")


def module_attribute(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return unavailable


def load_official_runtime(path):
    package = types.ModuleType("rwkv7_official")
    package.__package__ = package.__name__
    package.__path__ = []
    package.__file__ = str(path)
    sys.modules[package.__name__] = package
    kernel = types.ModuleType(f"{package.__name__}.kernel")
    kernel.__path__ = []
    sys.modules[kernel.__name__] = kernel
    for name in ("state", "decode"):
        module = types.ModuleType(f"{kernel.__name__}.{name}")
        module.__getattr__ = module_attribute
        sys.modules[module.__name__] = module
    source = path.read_text(encoding="utf-8")
    exec(compile(source, str(path), "exec"), package.__dict__)
    return package


def model_name(aot_name):
    if aot_name == "token_embd.weight":
        return "emb.weight"
    if aot_name == "output.weight":
        return "head.weight"
    if aot_name.startswith("output_norm."):
        return "ln_out." + aot_name.rsplit(".", 1)[1]
    parts = aot_name.split(".")
    if len(parts) < 3 or parts[0] != "blk" or not parts[1].isdigit():
        raise ValueError(f"unsupported AOT tensor {aot_name}")
    suffix = ".".join(parts[2:])
    suffix = suffix.replace("pre_norm.", "ln0.")
    suffix = suffix.replace("attn_norm.", "ln1.")
    suffix = suffix.replace("ffn_norm.", "ln2.")
    suffix = suffix.replace("attn.", "att.")
    return f"blocks.{parts[1]}.{suffix}"


def load_model(weights, runtime):
    config = weights.config
    model_config = runtime.RWKV7Config(
        vocab_size=config["vocab_size"],
        hidden_size=config["hidden_size"],
        num_hidden_layers=config["num_hidden_layers"],
        head_size=config["head_dim"],
        intermediate_size=config["intermediate_size"],
        decay_lora_rank=config["decay_low_rank_dim"],
        a_lora_rank=config["a_low_rank_dim"],
        gate_lora_rank=config["gate_low_rank_dim"],
        value_lora_rank=config["v_low_rank_dim"],
        layer_norm_epsilon=config["norm_eps"],
        kernel_backend="torch",
        recurrent_state_dtype="float32",
    )
    with torch.device("meta"):
        model = runtime.RWKV7ForCausalLM(model_config)
    state_dict = {}
    for aot_name, tensor in weights.tensors.items():
        value = np.asarray(tensor, dtype=np.float32)
        if value.shape == (1, 1, config["hidden_size"]):
            value = value.reshape(config["hidden_size"])
        state_dict[model_name(aot_name)] = torch.from_numpy(value.copy())
    model.load_state_dict(state_dict, strict=True, assign=True)
    return model.eval()


def decode_tokens(path, token_ids):
    tokens, _, _ = parse_tokenizer(path.read_bytes())
    return b"".join(tokens[token] for token in token_ids).decode(
        "utf-8", errors="replace"
    )


def event(state, token_id, logits, hidden, layer, logit_ids):
    selected = sorted(set(logit_ids + [int(torch.argmax(logits))]))
    matrix = state.layer_states[layer].time_matrix[0].detach().cpu().numpy()
    return {
        "token_id": token_id,
        "argmax": int(torch.argmax(logits)),
        "hidden_layer": layer,
        "hidden_values": [
            float(value) for value in hidden.detach().cpu().numpy()[:8]
        ],
        "hidden_sha256": tensor_digest(hidden.detach().cpu().numpy()),
        "state_matrix_values": [
            float(value) for value in matrix.reshape(-1)[:8]
        ],
        "state_matrix_sha256": tensor_digest(matrix),
        "logits": {
            str(index): float(logits[index])
            for index in selected
        },
        "state_bytes": sum(
            item.channel.numel() * item.channel.element_size()
            + item.time_shift.numel() * item.time_shift.element_size()
            + item.time_matrix.numel() * item.time_matrix.element_size()
            for item in state.layer_states
        ),
    }


def capture(model, token_ids, generated_count, layer, logit_ids):
    state = None
    events = []
    generated = []
    hidden = None
    outputs = model.blocks[layer].register_forward_hook(
        lambda _module, _args, output: captured_hidden.append(
            output[0].detach()
        )
    )
    try:
        for _position in range(len(token_ids) + generated_count):
            token_id = (
                token_ids[_position] if _position < len(token_ids)
                else int(torch.argmax(logits))
            )
            if _position >= len(token_ids):
                generated.append(token_id)
            captured_hidden = []
            with torch.inference_mode():
                result = model(
                    torch.tensor([[token_id]]),
                    past_key_values=state,
                    sequence_mode="token",
                    use_cache=True,
                    logits_to_keep=1,
                )
            logits = result.logits[0, 0]
            state = result.past_key_values
            hidden = captured_hidden[-1][0]
            events.append(
                event(state, token_id, logits, hidden, layer, logit_ids)
            )
    finally:
        outputs.remove()
    return events, generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aot", required=True, type=Path)
    parser.add_argument("--tokenizer-aot", required=True, type=Path)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--prompt", default="Hello world")
    parser.add_argument("--generate", type=int, default=1)
    parser.add_argument("--capture-layer", type=int, default=0)
    parser.add_argument("--capture-logit-id", action="append", type=int,
                        default=[])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    weights = RWKV7Weights(args.aot)
    tokenizer = parse_tokenizer(args.tokenizer_aot.read_bytes())
    token_ids = encode(*tokenizer, args.prompt)
    model = load_model(weights, load_official_runtime(args.runtime))
    events, generated = capture(
        model, token_ids, args.generate,
        args.capture_layer, args.capture_logit_id,
    )
    output = {
        "prompt_token_ids": token_ids,
        "generated_token_ids": generated,
        "generated_text": decode_tokens(args.tokenizer_aot, generated),
        "events": events,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
