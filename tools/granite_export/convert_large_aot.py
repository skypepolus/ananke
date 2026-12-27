#!/usr/bin/env python3
"""Convert larger dense models (70B to 123B) into Moirae AOT weights.

These run on the Granite 4.2 engine. Q4_K_M is streamed directly through the
K-quant worker, so no 140-250 GB FP16 intermediate is required.
Devstral 2's FP8 weights are dequantized with their per-matrix scales.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen_export"))
import convert_deepseek_safetensors_aot as base  # noqa: E402

COMMON = {
    "hidden_size": 8192,
    "num_hidden_layers": 80,
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "tie_word_embeddings": False,
}
# Per-model values; they must agree with include/granite_config.h.
# The second item is the tensor count per layer (9 weights, plus q/k/v biases for Qwen);
# the third an MLP width to pad to (see MLP_PADDED_SIZE in the base converter).
MODELS = {
    "r1-llama-70b": ({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "intermediate_size": 28672,
        "vocab_size": 128256,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        # Implemented by the engine's RoPE kernels with exactly these values.
        "rope_scaling": {"factor": 8.0, "high_freq_factor": 4.0, "low_freq_factor": 1.0,
                         "original_max_position_embeddings": 8192, "rope_type": "llama3"},
        "attention_bias": False,
        "mlp_bias": False,
    }, 9, None),
    "qwen-72b": ({
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "intermediate_size": 29568,
        "vocab_size": 152064,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
    # 29568 is 115.5 K-quant blocks; the engine is built for 29696.
    }, 12, 29696),
    # Mistral's FP8 checkpoint of Devstral 2. The vision tower is not part of the text model.
    "devstral-123b": ({
        "architectures": ["Ministral3ForCausalLM"],
        "model_type": "ministral3",
        "hidden_size": 12288,
        "num_hidden_layers": 88,
        "num_attention_heads": 96,
        "head_dim": 128,
        "hidden_act": "silu",
        "intermediate_size": 28672,
        "vocab_size": 131072,
        "rms_norm_eps": 1e-5,
        "sliding_window": None,
        # YaRN as the engine's RoPE kernels implement it (include/granite_config.h).
        "rope_parameters": {
            "beta_fast": 4.0, "beta_slow": 1.0, "factor": 64.0, "mscale": 1.0, "mscale_all_dim": 0.0,
            "original_max_position_embeddings": 4096, "llama_4_scaling_beta": 0.0,
            "rope_theta": 1000000.0, "rope_type": "yarn", "type": "yarn",
        },
        "quantization_config": {
            "activation_scheme": "static", "dequantize": False, "quant_method": "fp8",
            "modules_to_not_convert": ["model.vision_tower", "model.multi_modal_projector", "lm_head"],
            "weight_block_size": None,
        },
    }, 9, None),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chunk-mib", type=int, default=64)
    parser.add_argument("--precision", choices=base.PRECISIONS, default="fp16",
                        help="matrix format; q8_0-as-fp16 writes the Q8_0 values as FP16 for testing")
    parser.add_argument("--quantizer", type=Path,
                        help="moirae_quantize, required for direct q4_k_m conversion")
    args = parser.parse_args()
    config, tensors_per_layer, mlp_padded = MODELS[args.model]
    base.MLP_PADDED_SIZE = mlp_padded
    base.EXPECTED_CONFIG = {**COMMON, **config}
    base.TENSORS_PER_LAYER = tensors_per_layer
    base.PRECISION = args.precision
    try:
        base.convert(args.input_dir, args.output, args.chunk_mib * 1024 * 1024,
                     quantizer=args.quantizer)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Conversion failed: {error}") from error
    print(f"Export completed: {args.output}")


if __name__ == "__main__":
    main()
