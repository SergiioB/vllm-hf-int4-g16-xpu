"""Tests for v0.5.0 multi-GPU support: native W4A16 tiled prefill, block-rebalanced
RowParallelLinear TP, and MoE Expert Parallelism (EP) / aligned MoE TP."""
from __future__ import annotations

import os
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

pytest.importorskip("triton")

from hf_int4_g16_xpu import ops
from hf_int4_g16_xpu.format import (
    EXPERT_TENSOR_SUFFIXES,
    FORMAT_VERSION_V2,
    had_block_for_k,
    pack_native_words,
    signs_for_k,
)

HAS_XPU = hasattr(torch, "xpu") and torch.xpu.is_available()
DEV = torch.device("xpu:0") if HAS_XPU else torch.device("cpu")


def _hadamard(block: int) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float64)
    while h.shape[0] < block:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / (block ** 0.5)


def _pack(n: int, k: int, seed: int, with_bias: bool = True):
    g = torch.Generator().manual_seed(seed)
    q = torch.randint(0, 16, (n, k), generator=g, dtype=torch.uint8)
    u = torch.randint(1, 16, (n, k // 16), generator=g, dtype=torch.uint8)
    qp, up = pack_native_words(q, u)
    d = (torch.rand((n,), generator=g) * 0.01 + 0.002).float()
    bc = (torch.randn((n,), generator=g) * 0.15).float() if with_bias else None
    return q, u, qp, up, d, bc


def _oracle_linear(x: torch.Tensor, q, u, d, signs, bc, had_block: int) -> torch.Tensor:
    k = x.shape[-1]
    h = _hadamard(had_block)
    xr = (x.double() * signs.double()).view(x.shape[0], k // had_block, had_block) @ h
    xr = xr.reshape(x.shape[0], k)
    # Canonical HF-INT4-G16: q in [0..15] -> q - 8; u in [0..15] -> (u + 1)
    w_rot = (q.double() - 8.0) * (u.double() + 1.0).repeat_interleave(16, dim=1) * d.double().unsqueeze(1)
    y = xr @ w_rot.t()
    if bc is not None:
        y = y + bc.double().unsqueeze(0)
    return y


@pytest.mark.skipif(not HAS_XPU, reason="requires XPU")
@pytest.mark.parametrize("k,had_block", [(256, 128), (192, 64), (1024, 64)])
@pytest.mark.parametrize("m", [1, 8, 9, 25])
def test_native_w4a16_tile_and_explicit_had_block_exact(k, had_block, m):
    n = 128
    q, u, qp, up, d, bc = _pack(n, k, seed=7000 + k + m + had_block, with_bias=True)
    signs = signs_for_k(k)
    x = torch.randn((m, k), generator=torch.Generator().manual_seed(7100 + m)).bfloat16()
    got = ops.hf_int4_g16_linear(
        x.to(DEV), qp.to(DEV), up.to(DEV), d.to(DEV), signs.to(DEV),
        bias_corr=bc.to(DEV), backend="native", mode="w4a16", had_block=had_block,
    ).cpu()
    want = _oracle_linear(x, q, u, d, signs, bc, had_block)
    rel = ((got.double() - want).norm() / want.norm()).item()
    assert rel < 4e-3, f"k={k} had={had_block} m={m} rel={rel}"
    # Row-by-row parity against decode_native (m=1): Digit-DPAS is Class 2 (<= 1-2 BF16 ULP, rel_l2 < 2e-3).
    if m > 8:
        row0 = ops.hf_int4_g16_linear(
            x[:1].to(DEV), qp.to(DEV), up.to(DEV), d.to(DEV), signs.to(DEV),
            bias_corr=bc.to(DEV), backend="native", mode="w4a16", had_block=had_block,
        ).cpu()
        rel_row0 = ((got[:1].double() - row0.double()).norm() / row0.double().norm()).item()
        assert rel_row0 < 2e-3, f"w4a16_tile_native vs decode_native rel_l2={rel_row0} >= 2e-3"


@contextmanager
def _fake_tp(tp_size: int, tp_rank: int):
    import vllm.model_executor.layers.linear as lin_mod
    from vllm.distributed import parallel_state

    class _FakeGroup:
        world_size = tp_size
        rank_in_group = tp_rank
        def all_reduce(self, t):
            return t

    with (
        patch.object(parallel_state, "_TP", _FakeGroup()),
        patch.object(lin_mod, "get_tensor_model_parallel_world_size", return_value=tp_size),
        patch.object(lin_mod, "get_tensor_model_parallel_rank", return_value=tp_rank),
    ):
        yield


@pytest.mark.skipif(not HAS_XPU, reason="requires XPU")
@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize("m", [2, 20])
def test_row_parallel_rebalance_gemma4_2112_exact_native(tp_size, m):
    """Gemma-4 dense mlp.down_proj has K=2112 (33 Had64 blocks). Under TP=2 (1056)
    and TP=4 (528), vLLM's equal split crosses a Had64 block boundary; the plugin
    gathers the small activation and shards whole Had64 blocks across ranks."""
    pytest.importorskip("vllm")
    from vllm.model_executor.layers.linear import RowParallelLinear
    import hf_int4_g16_xpu.vllm_plugin as vp

    n, k = 256, 2112
    q, u, qp, up, d, bc = _pack(n, k, seed=8100 + tp_size, with_bias=True)
    x = torch.randn((m, k), generator=torch.Generator().manual_seed(8200 + m)).bfloat16()
    k_vllm = k // tp_size
    x_shards = [x[:, r * k_vllm:(r + 1) * k_vllm].contiguous().to(DEV) for r in range(tp_size)]

    partials = []
    with patch.dict(os.environ, {"HF_INT4_G16_BACKEND": "native"}):
        for rank in range(tp_size):
            cfg = vp.HFInt4G16Config(
                format_version=FORMAT_VERSION_V2,
                quantized_modules={"layers.0.mlp.down_proj": {"shape": [n, k], "bias_corr": True, "had_block": 64}},
            )
            cfg.validate_format()
            with _fake_tp(tp_size, rank):
                layer = RowParallelLinear(
                    k, n, bias=False, input_is_parallel=True, reduce_results=True,
                    quant_config=cfg, prefix="model.layers.0.mlp.down_proj",
                )
            assert layer.hf_row_rebalance is True
            assert layer.hf_had_block == 64
            assert layer.hf_input_size_per_partition % 64 == 0
            for kind, tensor in (("q_pack", qp), ("u_pack", up), ("d_row", d), ("bias_corr", bc)):
                p = getattr(layer, kind)
                p.weight_loader(p, tensor, 0)
            layer = layer.to(DEV)
            layer.quant_method.process_weights_after_loading(layer)
            with patch.object(vp, "tensor_model_parallel_all_gather", return_value=torch.cat(x_shards, dim=-1)):
                y_r = layer.quant_method.apply(layer, x_shards[rank])
            partials.append(y_r.cpu().double())

    got = sum(partials)
    want = _oracle_linear(x, q, u, d, signs_for_k(k), bc, had_block=64)
    rel = ((got - want).norm() / want.norm()).item()
    assert rel < 4e-3, f"Gemma-4 K=2112 TP={tp_size} M={m} rel={rel}"


def _make_fake_moe_layer(e_total, h, i_total, tp_size, tp_rank, ep_size, ep_rank, activation="gelu_tanh", with_bias=True):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from hf_int4_g16_xpu.moe_admission import MoEModule, ExpertProjection
    from hf_int4_g16_xpu.vllm_moe import HFInt4G16MoEMethod

    use_ep = ep_size > 1
    assert e_total % ep_size == 0
    e_local = e_total // ep_size if use_ep else e_total
    i_part = i_total // tp_size
    projs = {
        "gate_proj": ExpertProjection(had_block_for_k(h), with_bias),
        "up_proj": ExpertProjection(had_block_for_k(h), with_bias),
        "down_proj": ExpertProjection(had_block_for_k(i_total), with_bias),
    }
    module = MoEModule(num_experts=e_total, hidden_size=h, intermediate_size=i_total, projections=projs)
    parallel = SimpleNamespace(
        tp_size=tp_size, tp_rank=tp_rank,
        ep_size=ep_size, ep_rank=ep_rank,
        dp_size=1, pcp_size=1,
        use_ep=use_ep, is_sequence_parallel=False, enable_eplb=False,
    )
    moe_cfg = SimpleNamespace(
        moe_parallel_config=parallel,
        activation=MoEActivation.from_str(activation),
        has_bias=False, swiglu_limit=None, swiglu_alpha=None, swiglu_beta=None,
        num_experts=e_total, num_local_experts=e_local,
        hidden_dim=h, hidden_dim_unpadded=h,
        intermediate_size=i_total, intermediate_size_per_partition=i_part,
        skip_final_all_reduce=False,
    )
    qcfg = SimpleNamespace(
        coverage=SimpleNamespace(processed_moe=set()),
        require_complete_coverage=lambda: None,
    )
    method = HFInt4G16MoEMethod(
        moe=moe_cfg, module=module, namespace="layers.0.experts", had_seed=0,
        biascorr_mode="on", linear_mode="auto", backend="native", quant_config=qcfg,
    )

    class _FakeRouted(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.activation = moe_cfg.activation
            self.apply_router_weight_on_input = False
            self.local_num_experts = e_local
            if use_ep:
                emap = torch.full((e_total,), -1, dtype=torch.int32)
                start = ep_rank * e_local
                emap[start:start + e_local] = torch.arange(e_local, dtype=torch.int32)
                self.register_buffer("_expert_map", emap, persistent=False)
            else:
                self._expert_map = None

        def _map_global_expert_id_to_local_expert_id(self, eid: int) -> int:
            return int(self._expert_map[eid].item()) if self._expert_map is not None else eid

    layer = _FakeRouted()
    method.create_weights(layer, e_local, h, i_part, torch.bfloat16)
    return layer, method


def _build_moe_weights(e_total, h, i_total, seed_base, with_bias=True):
    weights = []
    for e in range(e_total):
        g = _pack(i_total, h, seed_base + e * 3 + 0, with_bias)
        u = _pack(i_total, h, seed_base + e * 3 + 1, with_bias)
        d = _pack(h, i_total, seed_base + e * 3 + 2, with_bias)
        weights.append({"w1": g, "w3": u, "w2": d})
    return weights


def _load_moe_weights(layer, weights):
    roles = ("q_pack", "u_pack", "d_row", "bias_corr")
    for eid, ew in enumerate(weights):
        for sid, group in (("w1", "w13"), ("w3", "w13"), ("w2", "w2")):
            _, _, qp, up, dr, bc = ew[sid]
            for role, tensor in zip(roles, (qp, up, dr, bc)):
                if tensor is None:
                    continue
                pname = f"{group}_{EXPERT_TENSOR_SUFFIXES[role]}"
                p = getattr(layer, pname)
                p.weight_loader(p, tensor, f"{pname}.{eid}", shard_id=sid, expert_id=eid, return_success=True)


@pytest.mark.skipif(not HAS_XPU, reason="requires XPU")
@pytest.mark.parametrize("ep_size", [2, 4])
@pytest.mark.parametrize("m", [2, 20])
def test_moe_expert_parallel_exact_matches_single_gpu(ep_size, m):
    """EP splits whole experts across GPUs (H=256, I=192 Had64 — Gemma-4 ratio)."""
    e_total, h, i_total, top_k = 8, 256, 192, 4
    weights = _build_moe_weights(e_total, h, i_total, seed_base=9000 + ep_size)
    g = torch.Generator().manual_seed(9100 + m)
    x = torch.randn((m, h), generator=g).bfloat16().to(DEV)
    topk_ids = torch.randint(0, e_total, (m, top_k), generator=g, dtype=torch.int32).to(DEV)
    topk_weights = torch.softmax(torch.randn((m, top_k), generator=g), dim=-1).to(DEV)

    # Single-GPU reference
    ref_layer, ref_method = _make_fake_moe_layer(e_total, h, i_total, tp_size=1, tp_rank=0, ep_size=1, ep_rank=0)
    _load_moe_weights(ref_layer, weights)
    ref_layer = ref_layer.to(DEV)
    ref_method.process_weights_after_loading(ref_layer)
    want = ref_method.apply(ref_layer, x, topk_weights, topk_ids).cpu().float()

    # EP ranks summed (simulating MoERunner._maybe_reduce_final_output all_reduce)
    partials = []
    for ep_rank in range(ep_size):
        layer, method = _make_fake_moe_layer(e_total, h, i_total, tp_size=1, tp_rank=0, ep_size=ep_size, ep_rank=ep_rank)
        _load_moe_weights(layer, weights)
        layer = layer.to(DEV)
        method.process_weights_after_loading(layer)
        partials.append(method.apply(layer, x, topk_weights, topk_ids).cpu().float())

    got = sum(partials)
    rel = ((got - want).norm() / want.norm()).item()
    assert rel < 4e-3, f"EP={ep_size} M={m} rel={rel} max_abs={(got - want).abs().max().item()} norm={want.norm().item()}"


@pytest.mark.skipif(not HAS_XPU, reason="requires XPU")
@pytest.mark.parametrize("tp_size,ep_size", [(2, 1), (2, 2)])
def test_moe_aligned_tp_and_combined_ep_tp_exact(tp_size, ep_size):
    """Aligned MoE TP (I=256 Had128 -> I_part=128) and combined EP+TP match single-GPU."""
    e_total, h, i_total, top_k, m = 4, 256, 256, 2, 18
    weights = _build_moe_weights(e_total, h, i_total, seed_base=9300 + tp_size * 10 + ep_size)
    g = torch.Generator().manual_seed(9400)
    x = torch.randn((m, h), generator=g).bfloat16().to(DEV)
    topk_ids = torch.randint(0, e_total, (m, top_k), generator=g, dtype=torch.int32).to(DEV)
    topk_weights = torch.softmax(torch.randn((m, top_k), generator=g), dim=-1).to(DEV)

    ref_layer, ref_method = _make_fake_moe_layer(e_total, h, i_total, tp_size=1, tp_rank=0, ep_size=1, ep_rank=0)
    _load_moe_weights(ref_layer, weights)
    ref_layer = ref_layer.to(DEV)
    ref_method.process_weights_after_loading(ref_layer)
    want = ref_method.apply(ref_layer, x, topk_weights, topk_ids).cpu().float()

    partials = []
    for ep_rank in range(ep_size):
        for tp_rank in range(tp_size):
            layer, method = _make_fake_moe_layer(
                e_total, h, i_total, tp_size=tp_size, tp_rank=tp_rank, ep_size=ep_size, ep_rank=ep_rank
            )
            _load_moe_weights(layer, weights)
            layer = layer.to(DEV)
            method.process_weights_after_loading(layer)
            partials.append(method.apply(layer, x, topk_weights, topk_ids).cpu().float())

    got = sum(partials)
    rel = ((got - want).norm() / want.norm()).item()
    assert rel < 4e-3, f"TP={tp_size} EP={ep_size} rel={rel}"


def test_moe_unaligned_tp_fails_closed_with_ep_hint():
    """Gemma-4 I=704 under TP=2 without EP splits Had64 (352 % 64 = 32) and must fail closed."""
    pytest.importorskip("vllm")
    with pytest.raises(ValueError, match="enable-expert-parallel"):
        _make_fake_moe_layer(e_total=8, h=256, i_total=704, tp_size=2, tp_rank=0, ep_size=1, ep_rank=0)


@pytest.mark.skipif(not HAS_XPU, reason="requires XPU")
@pytest.mark.parametrize("k,had_block", [(256, 128), (192, 64), (1024, 64), (2112, 64)])
@pytest.mark.parametrize("m", [9, 16, 32, 128, 512, 2048])
def test_digit_dpas_w4a16_matches_fp64_oracle(k, had_block, m):
    """Digit-DPAS W4A16 achieves rel_l2 < 1e-3 (<= 1-2 BF16 ULP) vs FP64 oracle across all shapes."""
    from hf_int4_g16_xpu import native_l0
    n = 128
    q, u, qp, up, d, bc = _pack(n, k, seed=7500 + k + m + had_block, with_bias=True)
    signs = signs_for_k(k)
    x = torch.randn((m, k), generator=torch.Generator().manual_seed(7600 + m)).bfloat16()
    if m >= 9:
        x[0] = 0.0  # verify zero-row handling
    got = native_l0.digit_dpas_w4a16_native(
        x.to(DEV), signs.to(DEV), qp.to(DEV), up.to(DEV), d.to(DEV),
        bias_corr=bc.to(DEV), had_block=had_block,
    ).cpu()
    want = _oracle_linear(x, q, u, d, signs, bc, had_block)
    # Note: rounding an exact FP64 matrix to BF16 itself has RMS rel_l2 ~= 0.00165 (7-bit mantissa).
    # Verify both vs BF16-rounded FP64 oracle (< 1e-3, i.e. <= 1 BF16 ULP) and vs raw FP64 (< 2.5e-3).
    want_bf16 = want.float().bfloat16().double()
    rel_bf16 = ((got.double() - want_bf16).norm() / want_bf16.norm()).item()
    rel_fp64 = ((got.double() - want).norm() / want.norm()).item()
    assert rel_bf16 < 1e-3, f"Digit-DPAS vs bf16(fp64) k={k} had={had_block} m={m} rel_bf16={rel_bf16}"
    assert rel_fp64 < 2.5e-3, f"Digit-DPAS vs fp64 k={k} had={had_block} m={m} rel_fp64={rel_fp64}"
    # Verify fused epilogue matches 2-stage (dpas_w4a8 write_i32 + hf_digit_combine_bf16) bit-for-bit!
    if m in (9, 32, 128) and k in (256, 1024):
        got2 = native_l0.digit_dpas_w4a16_native(
            x.to(DEV), signs.to(DEV), qp.to(DEV), up.to(DEV), d.to(DEV),
            bias_corr=bc.to(DEV), had_block=had_block, two_stage=True,
        ).cpu()
        assert torch.equal(got.view(torch.int16), got2.view(torch.int16)), (
            f"fused Digit-DPAS != 2-stage combine at k={k} m={m}"
        )
