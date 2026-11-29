"""Tiny random checkpoints for CPU tests of the converter, the GPTQ quantizer and the manifest."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from hf_int4_g16_xpu.format import FORMAT_VERSION, HAD_SEED, had_block_for_k, quantize_pack_hf_int4
from hf_int4_g16_xpu.tensor_manifest import packed_sha256, tensor_sha256

H, I, NH, NKV, HD = 256, 512, 2, 1, 128
PROJECTIONS = {"self_attn.q_proj": (NH * HD, H), "self_attn.k_proj": (NKV * HD, H),
               "self_attn.v_proj": (NKV * HD, H), "self_attn.o_proj": (H, NH * HD),
               "mlp.gate_proj": (I, H), "mlp.up_proj": (I, H), "mlp.down_proj": (H, I)}

QWEN35_TEXT = {
    "attention_bias": False, "attention_dropout": 0.0, "attn_output_gate": True, "bos_token_id": 248044,
    "dtype": "bfloat16", "eos_token_id": 248044, "full_attention_interval": 4, "head_dim": 128,
    "hidden_act": "silu", "hidden_size": 256, "initializer_range": 0.02, "intermediate_size": 512,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 1,
    "linear_num_value_heads": 2, "linear_value_head_dim": 128, "mamba_ssm_dtype": "float32",
    "max_position_embeddings": 262144, "model_type": "qwen3_5_text", "mtp_num_hidden_layers": 0,
    "mtp_use_dedicated_embeddings": False, "num_attention_heads": 2, "num_hidden_layers": 4,
    "num_key_value_heads": 1, "output_gate_type": "swish", "pad_token_id": None, "partial_rotary_factor": 0.25,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25,
                        "rope_theta": 10000000, "rope_type": "default"},
    "tie_word_embeddings": False, "use_cache": True, "vocab_size": 96,
}


def write_checkpoint(root: Path, config: dict, tensors: dict[str, torch.Tensor]) -> Path:
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(config))
    save_file(tensors, str(root / "model.safetensors"))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: "model.safetensors" for k in tensors}}))
    return root


def make_llama(root: Path, layers: int = 2, vocab: int = 96, seed: int = 1, weight_std: float | None = None):
    """A random Llama checkpoint with Had128-eligible shapes.  Returns (root, tensors)."""
    cfg = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": H,
           "intermediate_size": I, "num_hidden_layers": layers, "num_attention_heads": NH,
           "num_key_value_heads": NKV, "head_dim": HD, "vocab_size": vocab, "rms_norm_eps": 1e-5,
           "rope_theta": 10000.0, "tie_word_embeddings": False, "max_position_embeddings": 4096,
           "hidden_act": "silu", "torch_dtype": "bfloat16"}
    g = torch.Generator().manual_seed(seed)
    t = {"model.embed_tokens.weight": torch.randn(vocab, H, generator=g).bfloat16(),
         "model.norm.weight": torch.ones(H).bfloat16(),
         "lm_head.weight": (torch.randn(vocab, H, generator=g) * 0.2).bfloat16()}
    for layer in range(layers):
        t[f"model.layers.{layer}.input_layernorm.weight"] = torch.ones(H).bfloat16()
        t[f"model.layers.{layer}.post_attention_layernorm.weight"] = torch.ones(H).bfloat16()
        for name, shape in PROJECTIONS.items():
            w = torch.randn(*shape, generator=g)
            w = w * weight_std if weight_std is not None else w / shape[1] ** 0.5
            t[f"model.layers.{layer}.{name}.weight"] = w.bfloat16()
    return write_checkpoint(root, cfg, t), t


def make_qwen35(root: Path):
    """A random Qwen3.5 text checkpoint (3 GDN layers and 1 full-attention layer)."""
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

    cfg = {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
           "text_config": QWEN35_TEXT, "tie_word_embeddings": False}
    torch.manual_seed(2)
    model = Qwen3_5TextModel(Qwen3_5TextConfig(**QWEN35_TEXT)).to(torch.bfloat16)
    t = {"model.language_model." + k: v.contiguous() for k, v in model.state_dict().items()}
    t["lm_head.weight"] = (torch.randn(QWEN35_TEXT["vocab_size"], QWEN35_TEXT["hidden_size"]) * 0.2).bfloat16()
    return write_checkpoint(root, cfg, t), t


def write_rtn_as_packed(packed_dir: Path, tensors: dict[str, torch.Tensor], layers: int | list[int],
                        quantizer: str = "rtn_as_precomputed"):
    """Layer files holding the RTN solution of every projection, in the format ``--packed-from`` reads."""
    packed_dir.mkdir(parents=True)
    for layer in (range(layers) if isinstance(layers, int) else layers):
        out, meta = {}, {"quantizer": quantizer, "had_seed": str(HAD_SEED), "format_version": FORMAT_VERSION}
        for name in PROJECTIONS:
            prefix = f"model.layers.{layer}.{name}"
            packed = quantize_pack_hf_int4(tensors[prefix + ".weight"], seed=HAD_SEED, device="cpu")
            for role in ("q_pack", "u_pack", "d_row"):
                out[f"{prefix}.{role}"] = packed[role].contiguous()
            meta[prefix + ".src_sha256"] = tensor_sha256(tensors[prefix + ".weight"])
            meta[prefix + ".packed_sha256"] = packed_sha256(out[prefix + ".q_pack"], out[prefix + ".u_pack"], out[prefix + ".d_row"])
            meta[prefix + ".had_block"] = str(had_block_for_k(tensors[prefix + ".weight"].shape[1]))
        save_file(out, str(packed_dir / f"layer_{layer:02d}.safetensors"), metadata=meta)
    return packed_dir
