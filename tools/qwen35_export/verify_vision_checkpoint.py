#!/usr/bin/env python3
"""Check the vision AOT file against the Hugging Face vision tower with the real Qwen3.8 weights.

    python3 verify_vision_checkpoint.py --model-dir ~/.moirae/models/qwen3.8-27b \\
        --aot ~/.moirae/bin/qwen3.8-27b/qwen3_5_vision_aot.bin

A deterministic picture (gradients, a disc, a checkerboard) is cut into patches by vision_reference.patchify,
then encoded by the NumPy reference and by transformers' Qwen3_5VisionModel in float32. The two agree to the
FP16 rounding of the weights (about 4e-5 of the largest feature). `--features` saves the reference features
and `--patches` the patches, for checking another implementation (the Metal tower) on the same input.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_vision_aot as convert  # noqa: E402
import vision_reference as reference  # noqa: E402


def test_picture(height=192, width=256):
    rows, columns = np.mgrid[0:height, 0:width]
    picture = np.stack([columns * 255 // width, rows * 255 // height,
                        ((columns // 16 + rows // 16) % 2) * 200], -1).astype(np.uint8)
    picture[(rows - height // 2) ** 2 + (columns - width * 3 // 5) ** 2 < (height // 5) ** 2] = (230, 40, 40)
    return picture


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--aot", required=True, type=Path)
    parser.add_argument("--features", type=Path, help="save the reference features (.npy)")
    parser.add_argument("--patches", type=Path, help="save the patches (.npy)")
    args = parser.parse_args()

    import torch
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

    config = json.loads((args.model_dir / "config.json").read_text())
    dims = convert.VisionDimensions(config)
    patches, grid_h, grid_w = reference.patchify(test_picture(), dims)
    mine = reference.encode(patches, grid_h, grid_w, reference.load_weights(args.aot, dims), dims)

    model = Qwen3_5VisionModel(AutoConfig.from_pretrained(args.model_dir).vision_config).float().eval()
    index = json.loads((args.model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    state = {}
    for shard in sorted({file for name, file in index.items() if name.startswith("model.visual.")}):
        with safe_open(args.model_dir / shard, "pt") as handle:
            for name in handle.keys():
                if name.startswith("model.visual."):
                    state[name[len("model.visual."):]] = handle.get_tensor(name).float()
    model.load_state_dict(state, strict=True)
    with torch.no_grad():
        expected = model(torch.from_numpy(patches), grid_thw=torch.tensor([[1, grid_h, grid_w]])).pooler_output.numpy()
    difference = np.abs(mine - expected).max()
    print(f"grid {grid_h}x{grid_w}, {expected.shape[0]} tokens: largest difference {difference:.5f} "
          f"({difference / np.abs(expected).max():.1e} of the largest feature, {np.abs(expected).max():.1f})")
    if args.features:
        np.save(args.features, expected)
    if args.patches:
        np.save(args.patches, patches)
    if difference > 1e-3 * np.abs(expected).max():
        raise SystemExit("the reference tower and Hugging Face disagree")


if __name__ == "__main__":
    main()
