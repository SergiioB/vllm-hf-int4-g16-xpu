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


# ---------------------------------------------------------------------------
# Routed-MoE families (random weights, scaled like the dense Llama so that GPTQ has something to win)
# ---------------------------------------------------------------------------
MOE_EXPERTS, MOE_TOPK = 8, 3


def _fan_in_init(model, seed: int, embed_std: float = 1.0) -> None:
    """Weights ~ N(0, 1/K) for every matrix (experts too), embeddings ~ N(0, embed_std^2); norms, scalars and the
    router scales stay at their identity."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim >= 2:
                std = embed_std if "embed" in name else 1.0 / p.shape[-1] ** 0.5
                p.copy_(torch.randn(p.shape, generator=g) * std)


def _moe_checkpoint(root: Path, config: dict, state: dict[str, torch.Tensor], head: torch.Tensor | None):
    tensors = {k: v.detach().contiguous().to(torch.bfloat16) for k, v in state.items()}
    if head is not None:
        tensors["lm_head.weight"] = head.bfloat16()
    return write_checkpoint(root, config, tensors), tensors


# google/gemma-4-26B-A4B-it text_config with only the sizes shrunk.  Kept from the real file: the nested
# per-layer-type ``rope_parameters`` (proportional global RoPE), GQA with fewer global KV heads, local and global
# head dims that differ, ``attention_k_eq_v``, a dense MLP next to the experts, tied embeddings, ``dtype``.
# Widths: H=256 (Had128), dense and expert intermediate 192 (Had64, like the real 2112 and 704), global
# o_proj K=512.  ``final_logit_softcapping`` is 2.0 here (30.0 in the real model) so that the cap changes the
# tiny model's logits.
GEMMA4_TEXT = {
    "attention_bias": False, "attention_dropout": 0.0, "attention_k_eq_v": True, "bos_token_id": 2,
    "dtype": "bfloat16", "enable_moe_block": True, "eos_token_id": 1, "final_logit_softcapping": 2.0,
    "global_head_dim": 128, "head_dim": 64, "hidden_activation": "gelu_pytorch_tanh", "hidden_size": 256,
    "hidden_size_per_layer_input": 0, "initializer_range": 0.02, "intermediate_size": 192,
    "layer_types": ["sliding_attention", "full_attention"], "max_position_embeddings": 262144,
    "model_type": "gemma4_text", "moe_intermediate_size": 192, "num_attention_heads": 4, "num_experts": MOE_EXPERTS,
    "num_global_key_value_heads": 2, "num_hidden_layers": 2, "num_key_value_heads": 2, "num_kv_shared_layers": 0,
    "pad_token_id": 0, "rms_norm_eps": 1e-06,
    "rope_parameters": {"full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0,
                                           "rope_type": "proportional"},
                        "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}},
    "sliding_window": 8, "tie_word_embeddings": True, "top_k_experts": MOE_TOPK, "use_bidirectional_attention": "vision",
    "use_cache": True, "use_double_wide_mlp": False, "vocab_size": 96, "vocab_size_per_layer_input": 96,
}


def make_gemma4_moe(root: Path, seed: int = 5):
    """A Gemma-4 text MoE as the real conditional-generation checkpoint stores it: nested ``text_config``, weights
    under ``model.language_model.``, tied embeddings, fused routed experts next to a dense MLP, one sliding and
    one full-attention layer (the full one has no ``v_proj``: ``attention_k_eq_v``).  See ``GEMMA4_TEXT``."""
    from transformers import Gemma4TextConfig, Gemma4TextModel

    torch.manual_seed(seed)
    model = Gemma4TextModel(Gemma4TextConfig(**GEMMA4_TEXT))
    _fan_in_init(model, seed, embed_std=0.05)
    config = {"architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4", "text_config": GEMMA4_TEXT,
              "tie_word_embeddings": True}
    state = {"model.language_model." + k: v for k, v in model.state_dict().items()}
    root, tensors = _moe_checkpoint(root, config, state, None)
    return root, tensors, GEMMA4_TEXT


def _explode_experts(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Fused ``<ns>.experts.gate_up_proj/down_proj`` -> per-expert ``<ns>.experts.<e>.<proj>.weight`` keys."""
    out = {}
    for key, value in tensors.items():
        if key.endswith(".experts.gate_up_proj"):
            base = key[: -len("gate_up_proj")]
            inter = value.shape[1] // 2
            for e in range(value.shape[0]):
                out[f"{base}{e}.gate_proj.weight"] = value[e, :inter].clone()
                out[f"{base}{e}.up_proj.weight"] = value[e, inter:].clone()
        elif key.endswith(".experts.down_proj"):
            base = key[: -len("down_proj")]
            for e in range(value.shape[0]):
                out[f"{base}{e}.down_proj.weight"] = value[e].clone()
        else:
            out[key] = value
    return out


def make_olmoe(root: Path, vocab: int = 96, seed: int = 6):
    """An OLMoE (Had128 everywhere: H=256, expert intermediate 256), fused experts on disk, untied ``lm_head``."""
    from transformers import OlmoeConfig, OlmoeModel

    cfg = OlmoeConfig(
        vocab_size=vocab, hidden_size=256, intermediate_size=256, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=2, num_experts=MOE_EXPERTS, num_experts_per_tok=MOE_TOPK, max_position_embeddings=2048,
        tie_word_embeddings=False)
    torch.manual_seed(seed)
    model = OlmoeModel(cfg)
    _fan_in_init(model, seed)
    state = {"model." + k: v for k, v in model.state_dict().items()}
    head = torch.randn(vocab, 256, generator=torch.Generator().manual_seed(seed + 1)) * 0.2
    root, tensors = _moe_checkpoint(root, {**cfg.to_dict(), "architectures": ["OlmoeForCausalLM"]}, state, head)
    return root, tensors


def make_qwen3_moe(root: Path, vocab: int = 96, seed: int = 7):
    """A Qwen3-MoE (Had128) whose experts are stored one tensor per expert, as the public checkpoints are."""
    from transformers import Qwen3MoeConfig, Qwen3MoeModel

    cfg = Qwen3MoeConfig(
        vocab_size=vocab, hidden_size=256, intermediate_size=256, moe_intermediate_size=256, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=128, num_experts=MOE_EXPERTS,
        num_experts_per_tok=MOE_TOPK, decoder_sparse_step=1, mlp_only_layers=[], max_position_embeddings=2048,
        tie_word_embeddings=False)
    torch.manual_seed(seed)
    model = Qwen3MoeModel(cfg)
    _fan_in_init(model, seed)
    state = _explode_experts({"model." + k: v for k, v in model.state_dict().items()})
    head = torch.randn(vocab, 256, generator=torch.Generator().manual_seed(seed + 1)) * 0.2
    root, tensors = _moe_checkpoint(root, {**cfg.to_dict(), "architectures": ["Qwen3MoeForCausalLM"]}, state, head)
    return root, tensors


def make_qwen35_moe(root: Path, seed: int = 8):
    """A Qwen3.5-MoE text model (3 GDN layers + 1 full-attention layer, mrope): routed experts with Had64 ``down``
    (intermediate 192), a shared expert (256, Had128 gate/up and down) that reads the flattened ``[B*S, H]``
    tokens, router and ``shared_expert_gate`` outside the quantized set."""
    from transformers import Qwen3_5MoeTextConfig, Qwen3_5MoeTextModel

    text = {k: v for k, v in QWEN35_TEXT.items() if k != "intermediate_size"}
    text.update({"model_type": "qwen3_5_moe_text", "num_experts": MOE_EXPERTS, "num_experts_per_tok": MOE_TOPK,
                 "moe_intermediate_size": 192, "shared_expert_intermediate_size": 256})
    torch.manual_seed(seed)
    model = Qwen3_5MoeTextModel(Qwen3_5MoeTextConfig(**text))
    _fan_in_init(model, seed)
    config = {"architectures": ["Qwen3_5MoeForConditionalGeneration"], "model_type": "qwen3_5_moe", "text_config": text,
              "tie_word_embeddings": False}
    state = {"model.language_model." + k: v for k, v in model.state_dict().items()}
    head = torch.randn(text["vocab_size"], text["hidden_size"], generator=torch.Generator().manual_seed(seed + 1)) * 0.2
    root, tensors = _moe_checkpoint(root, config, state, head)
    return root, tensors, text
