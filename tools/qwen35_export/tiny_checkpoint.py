"""A small random Qwen3.5-architecture checkpoint, laid out like the released Qwen3.8-27B.

Used by the converter's tests (ananke) and the engine's (moirae): a few layers of each kind, bf16-rounded
random weights, the released tensor names, two shards and an index, and fake vision and MTP tensors the
converter must ignore.
"""
import json

import torch
from safetensors.torch import save_file
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

TEXT = dict(
    vocab_size=320, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
    num_key_value_heads=2, head_dim=32, linear_conv_kernel_dim=4, linear_key_head_dim=16,
    linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4, tie_word_embeddings=False,
    layer_types=["linear_attention"] * 3 + ["full_attention"], max_position_embeddings=256, rms_norm_eps=1e-6,
    rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                     "mrope_section": [1, 1, 2], "mrope_interleaved": True})
PROMPT = [5, 17, 3, 250, 9, 41, 100, 2]


def make_checkpoint(directory):
    """A random small model, rounded to bf16, saved the way the released checkpoint is laid out."""
    torch.manual_seed(7)
    model = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**TEXT))
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("A_log"):
                parameter.copy_(torch.log(torch.empty_like(parameter).uniform_(0.5, 4.0)))
            elif name.endswith("linear_attn.norm.weight"):
                parameter.copy_(1.0 + torch.randn_like(parameter) * 0.1)
            elif name.endswith("dt_bias") or name.endswith("norm.weight"):
                parameter.copy_(torch.randn_like(parameter) * 0.2)
            else:
                parameter.copy_(torch.randn_like(parameter) * 0.15)
            parameter.copy_(parameter.bfloat16().float())
    state = {("model.language_model." + name[len("model."):] if name.startswith("model.") else name):
             tensor.bfloat16().contiguous() for name, tensor in model.state_dict().items()}
    state["model.visual.patch_embed.proj.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
    state["mtp.fc.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
    names = sorted(state)
    halves = {"model-00001-of-00002.safetensors": names[:len(names) // 2],
              "model-00002-of-00002.safetensors": names[len(names) // 2:]}
    weight_map = {}
    for shard, members in halves.items():
        save_file({name: state[name] for name in members}, str(directory / shard), metadata={"format": "pt"})
        weight_map.update({name: shard for name in members})
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    config = dict(TEXT, attn_output_gate=True, attention_bias=False, hidden_act="silu",
                  model_type="qwen3_5_text", partial_rotary_factor=0.25, mtp_num_hidden_layers=1)
    (directory / "config.json").write_text(json.dumps(
        {"model_type": "qwen3_5", "tie_word_embeddings": False, "text_config": config}))
    return model.eval()


VISION = dict(depth=2, hidden_size=48, intermediate_size=96, num_heads=4, in_channels=3, patch_size=4,
              spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=32, num_position_embeddings=16)


def make_vision_checkpoint(directory, **overrides):
    """A random small vision tower in a checkpoint of its own, as model.visual.* tensors (bf16-rounded).

    `overrides` replace entries of VISION (for a head size of 72, like the real tower's, num_heads=2 and
    hidden_size=144). Returns the Hugging Face vision model, which the NumPy reference and the Metal tower
    are checked against.
    """
    from transformers import Qwen3_5VisionConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

    vision = dict(VISION, **overrides)
    torch.manual_seed(11)
    model = Qwen3_5VisionModel(Qwen3_5VisionConfig(**vision)).float()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("norm1.weight") or name.endswith("norm2.weight") or name == "merger.norm.weight":
                parameter.copy_(1.0 + torch.randn_like(parameter) * 0.1)
            else:
                parameter.copy_(torch.randn_like(parameter) * (0.4 if name.endswith("pos_embed.weight") else 0.15))
            parameter.copy_(parameter.bfloat16().float())
    state = {"model.visual." + name: tensor.bfloat16().contiguous() for name, tensor in model.state_dict().items()}
    save_file(state, str(directory / "model.safetensors"), metadata={"format": "pt"})
    (directory / "config.json").write_text(json.dumps(
        {"model_type": "qwen3_5", "vision_config": dict(vision, model_type="qwen3_5")}))
    return model.eval()
