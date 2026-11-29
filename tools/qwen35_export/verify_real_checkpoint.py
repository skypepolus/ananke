#!/usr/bin/env python3
"""Check a converted Qwen3.5-architecture AOT file against the Hugging Face model, on real weights.

A full float32 forward pass of a 27B model does not fit in memory, so this runs the first few layers
(the default 4 holds three Gated DeltaNet layers and one full-attention layer) of both the Hugging Face
implementation, loaded from the checkpoint, and reference.py, read from the AOT file, and compares the
logits of a prompt. Both use the same final norm and lm_head, so the comparison is exact up to the
FP16 (or Q8_0) rounding of the file.

    python3 verify_real_checkpoint.py --model-dir ~/.moirae/models/qwen3.8-27b \\
        --aot ~/.moirae/bin/qwen3.8-27b/fp16/qwen3_5_weights_aot.bin
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_safetensors_aot as convert  # noqa: E402
import reference  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--aot", required=True, type=Path)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--tokens", default="9707,11,1879,0,1096,374,264,1273")
    parser.add_argument("--tolerance", type=float, default=2e-2, help="allowed max |difference| over max |logit|")
    args = parser.parse_args()

    config = json.loads((args.model_dir / "config.json").read_text())
    text = dict(config.get("text_config", config))
    full = convert.Dimensions(config)
    layer_types = full.layer_types[:args.layers]
    text.update(num_hidden_layers=args.layers, layer_types=layer_types)
    for key in ("model_type", "architectures", "dtype", "mtp_num_hidden_layers", "mtp_use_dedicated_embeddings"):
        text.pop(key, None)
    model = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**text)).float().eval()

    weight_map = json.loads((args.model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    state, wanted = {}, {"model.language_model.embed_tokens.weight": "model.embed_tokens.weight",
                         "model.language_model.norm.weight": "model.norm.weight",
                         "lm_head.weight": "lm_head.weight"}
    for layer in range(args.layers):
        prefix = f"model.language_model.layers.{layer}."
        wanted.update({name: "model.layers." + name[len("model.language_model.layers."):]
                       for name in weight_map if name.startswith(prefix)})
    for shard in sorted({weight_map[name] for name in wanted}):
        with safe_open(args.model_dir / shard, framework="pt") as source:
            for name in source.keys():
                if name in wanted:
                    state[wanted[name]] = source.get_tensor(name).float()
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit(f"state mismatch: missing {missing[:3]}, unexpected {unexpected[:3]}")

    tokens = [int(t) for t in args.tokens.split(",")]
    with torch.no_grad():
        expected = model(torch.tensor([tokens])).logits[0].numpy()

    dims = copy.copy(full)
    dims.layers, dims.layer_types = args.layers, layer_types
    keep = lambda name: not name.startswith("blk.") or int(name.split(".")[1]) < args.layers  # noqa: E731
    weights = reference.load_weights(args.aot, full, keep)
    actual = reference.forward(tokens, weights, dims)
    scale = float(np.abs(expected).max())
    worst = float(np.abs(actual - expected).max())
    same = bool((actual.argmax(-1) == expected.argmax(-1)).all())
    print(f"layers {args.layers}: max |logit| {scale:.3f}, max difference {worst:.5f} "
          f"({worst / scale:.2%}), same argmax at every position: {same}")
    if worst > args.tolerance * scale or not same:
        raise SystemExit("FAILED: the AOT file does not reproduce the Hugging Face logits")
    print("ok")


if __name__ == "__main__":
    main()
