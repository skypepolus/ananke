#!/usr/bin/env python3
"""Capture a Hugging Face reference dump for Gemma 4 31B text parity.

Runs the pinned transformers Gemma4ForConditionalGeneration text tower on
one prompt (no generation, no cache) and records, as float32 .npz:

  token_ids      (seq,)            token ids fed to the model
  hidden_states  (61, seq, 5376)   [0] = scaled embedding output,
                                    [l + 1] = hidden state after layer l
  logits         (seq, 262144)     final softcapped logits

The Moirae Step 2a CPU oracle (engines/gemma-4-31b/backend/gemma4_prefill_cli.c)
is compared against this dump by tests/test_gemma4_hf_parity.py. The model
is loaded in its native BF16 dtype from a local checkpoint directory.

Requires torch and transformers (pinned at the commit in
moirae/engines/gemma-4-31b/SPEC.md). Run once on a torch-capable machine;
the committed parity test skips cleanly when the dump is absent.
"""

import argparse
import json
from pathlib import Path

import numpy as np

try:
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM
except ImportError as error:  # pragma: no cover - environment guard
    raise SystemExit(
        "capture_hf_oracle.py needs torch, tokenizers and transformers; "
        f"import failed: {error}"
    ) from error


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", required=True, type=Path,
                        help="local google/gemma-4-31B-it directory")
    parser.add_argument("--output", required=True, type=Path,
                        help="Output .npz path")
    parser.add_argument("--prompt", default="Hello",
                        help="Raw prompt text (tokenized with add_special_tokens=True)")
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    args = parser.parse_args()

    config_path = args.model_dir / "config.json"
    if not config_path.is_file():
        raise SystemExit(f"missing model config: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("architectures") != ["Gemma4ForConditionalGeneration"]:
        raise SystemExit(f"unsupported architectures: {config.get('architectures')!r}")

    if args.device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        device = args.device

    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    token_ids = tokenizer.encode(args.prompt, add_special_tokens=True).ids
    if not token_ids:
        raise SystemExit("prompt tokenized to zero tokens")

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, local_files_only=True, dtype=torch.bfloat16,
        low_cpu_mem_usage=True).to(device).eval()

    inputs = torch.tensor([token_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        result = model(input_ids=inputs, use_cache=False,
                       output_hidden_states=True, return_dict=True)
    hidden = np.stack([state[0].float().cpu().numpy()
                       for state in result.hidden_states])  # (61, seq, 5376)
    logits = result.logits[0].float().cpu().numpy()          # (seq, 262144)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, token_ids=np.asarray(token_ids, dtype=np.int64),
                        hidden_states=hidden, logits=logits)
    print(f"Wrote {args.output}: tokens={token_ids} hidden={hidden.shape} logits={logits.shape}")


if __name__ == "__main__":
    main()