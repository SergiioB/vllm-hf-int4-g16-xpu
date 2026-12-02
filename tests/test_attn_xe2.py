"""Tests for Xe2TurboQuantAttentionBackend: SWA, D=512, mm_prefix, softcap, bounded Chunked-LSE."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("vllm")
pytest.importorskip("triton")
from vllm.platforms import current_platform

if not current_platform.is_xpu():
    pytest.skip("Xe2TurboQuantAttentionBackend imports vLLM's XPU flash-attention", allow_module_level=True)

from hf_int4_g16_xpu.attn_xe2 import (
    Xe2TurboQuantAttentionBackend,
    Xe2TurboQuantAttentionImpl,
    Xe2TurboQuantMetadata,
    _chunk_kv_for_head_dim,
    register_xe2_attention_backend,
)

HAS_XPU = hasattr(torch, "xpu") and torch.xpu.is_available()
DEV = torch.device("xpu:0") if HAS_XPU else torch.device("cpu")



@pytest.fixture(autouse=True)
def _vllm_cfg_ctx():
    from vllm.config import VllmConfig, set_current_vllm_config
    cfg = VllmConfig()
    cfg.model_config = SimpleNamespace(max_model_len=524288, dtype=torch.bfloat16)
    with set_current_vllm_config(cfg):
        yield

def _ref_attention(q, k, v, scale, sliding_window=None, softcap=0.0, mm_ranges=None):
    # q: (Sq, Hq, D), k/v: (Sk, Hk, D), assumes q aligns to tail [Sk - Sq, Sk)
    sq, hq, d = q.shape
    sk, hk, _ = k.shape
    past = sk - sq
    rep = hq // hk
    qf = q.transpose(0, 1).float()
    kf = k.transpose(0, 1).repeat_interleave(rep, dim=0).float()
    vf = v.transpose(0, 1).repeat_interleave(rep, dim=0).float()
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
    if softcap > 0.0:
        scores = softcap * torch.tanh(scores / softcap)
    qp = torch.arange(past, sk, device=q.device)
    kp = torch.arange(0, sk, device=q.device)
    dist = qp[:, None] - kp[None, :]
    vis = dist >= 0
    if mm_ranges:
        for lo, hi in mm_ranges:  # inclusive, as vLLM builds them
            vis = vis | (((qp >= lo) & (qp <= hi))[:, None] & ((kp >= lo) & (kp <= hi))[None, :])
    if sliding_window is not None:
        vis = vis & (dist < sliding_window)
    scores = scores.masked_fill(~vis.unsqueeze(0), float("-inf"))
    p = torch.softmax(scores, dim=-1)
    return torch.matmul(p, vf).transpose(0, 1)


def test_backend_capabilities_and_registration():
    assert Xe2TurboQuantAttentionBackend.supports_sliding_window() is True
    assert Xe2TurboQuantAttentionBackend.supports_mm_prefix() is True
    assert Xe2TurboQuantAttentionBackend.supports_head_size(512) is True
    assert register_xe2_attention_backend() is True
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    assert AttentionBackendEnum.TURBOQUANT.get_class() is Xe2TurboQuantAttentionBackend


@pytest.mark.skipif(not HAS_XPU, reason="requires XPU")
@pytest.mark.parametrize("preset,min_cos", [
    ("turboquant_k8v4", 0.990),
    ("turboquant_4bit_nc", 0.985),
    ("turboquant_k3v4_nc", 0.968),
    ("turboquant_3bit_nc", 0.945),
])
@pytest.mark.parametrize("head_dim,sliding_window,softcap", [
    (128, None, 0.0),
    (256, 128, 0.0),   # Gemma-4 SWA head_dim=256
    (512, None, 30.0), # Gemma-4 full head_dim=512 + softcap
])
def test_swa_and_d512_decode_with_evicted_block_poisoning(preset, min_cos, head_dim, sliding_window, softcap):
    hq, hk, seq_len, block_size = 8, 2, 384, 16
    impl = Xe2TurboQuantAttentionImpl(
        num_heads=hq, head_size=head_dim, scale=1.0 / math.sqrt(head_dim),
        num_kv_heads=hk, sliding_window=sliding_window, kv_cache_dtype=preset,
        logits_soft_cap=softcap if softcap > 0 else None,
    )
    num_blocks = seq_len // block_size + 2
    # Logical layout (B, H, N, C) as vLLM passes to AttentionImpl
    kv_cache = torch.zeros((num_blocks, hk, block_size, impl.tq_config.slot_size_aligned),
                           dtype=torch.uint8, device=DEV)
    layer = torch.nn.Module()
    g = torch.Generator().manual_seed(4200 + head_dim)
    k = torch.randn((seq_len, hk, head_dim), generator=g).bfloat16().to(DEV)
    v = torch.randn((seq_len, hk, head_dim), generator=g).bfloat16().to(DEV)
    q = torch.randn((1, hq, head_dim), generator=g).bfloat16().to(DEV)
    slots = torch.arange(seq_len, dtype=torch.int64, device=DEV)
    impl.do_kv_cache_update(layer, k.reshape(seq_len, -1), v.reshape(seq_len, -1), kv_cache, slots)

    bt = torch.arange(num_blocks, dtype=torch.int32, device=DEV).unsqueeze(0)
    if sliding_window is not None:
        # Poison blocks strictly older than seq_len - sliding_window with NaN-inducing 0xFF
        # to prove SWA decode never reads evicted blocks!
        evicted_blocks = (seq_len - sliding_window) // block_size
        assert evicted_blocks >= 8
        kv_cache[:evicted_blocks].fill_(0xFF)
        bt[0, :evicted_blocks] = 0

    meta = Xe2TurboQuantMetadata(
        seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=DEV),
        slot_mapping=slots[-1:],
        block_table=bt,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=DEV),
        num_actual_tokens=1,
        max_query_len=1,
        max_seq_len=seq_len,
        is_prefill=False,
        num_decodes=1,
        num_decode_tokens=1,
    )
    out = impl.forward(layer, q.reshape(1, -1), k[-1:].reshape(1, -1), v[-1:].reshape(1, -1), kv_cache, meta)
    out = out.view(1, hq, head_dim)
    assert torch.isfinite(out).all(), "SWA decode hit poisoned evicted blocks or produced NaN"
    ref = _ref_attention(q, k, v, 1.0 / math.sqrt(head_dim), sliding_window=sliding_window, softcap=softcap)
    cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos >= min_cos, f"{preset} D={head_dim} swa={sliding_window} cos={cos:.5f} < {min_cos}"


@pytest.mark.skipif(not HAS_XPU, reason="requires XPU")
@pytest.mark.parametrize("head_dim,sliding_window,mm_ranges", [
    (128, None, None),
    (256, 160, [(32, 96)]),   # Gemma-4 SWA + multimodal bidirectional prefix
    (512, None, [(16, 80)]),  # Gemma-4 full D=512 + multimodal prefix
])
def test_chunked_lse_continuation_prefill_matches_reference(head_dim, sliding_window, mm_ranges):
    hq, hk, total_len, chunk, block_size = 8, 2, 512, 192, 16
    impl = Xe2TurboQuantAttentionImpl(
        num_heads=hq, head_size=head_dim, scale=1.0 / math.sqrt(head_dim),
        num_kv_heads=hk, sliding_window=sliding_window, kv_cache_dtype="turboquant_4bit_nc",
    )
    # Force multiple prefix dequant chunks even at short test length
    impl._chunk_kv = 128
    num_blocks = total_len // block_size + 4
    kv_cache = torch.zeros((num_blocks, hk, block_size, impl.tq_config.slot_size_aligned),
                           dtype=torch.uint8, device=DEV)
    layer = torch.nn.Module()
    g = torch.Generator().manual_seed(5500 + head_dim)
    q_all = torch.randn((total_len, hq, head_dim), generator=g).bfloat16().to(DEV)
    k_all = torch.randn((total_len, hk, head_dim), generator=g).bfloat16().to(DEV)
    v_all = torch.randn((total_len, hk, head_dim), generator=g).bfloat16().to(DEV)
    bt = torch.arange(num_blocks, dtype=torch.int32, device=DEV).unsqueeze(0)

    outs = []
    pos = 0
    while pos < total_len:
        end = min(pos + chunk, total_len)
        qlen = end - pos
        slots = torch.arange(pos, end, dtype=torch.int64, device=DEV)
        impl.do_kv_cache_update(
            layer, k_all[pos:end].reshape(qlen, -1), v_all[pos:end].reshape(qlen, -1), kv_cache, slots
        )
        # Poison strictly-evicted blocks before this chunk's SWA window!
        if sliding_window is not None and pos > sliding_window:
            ev = (pos - (sliding_window - 1)) // block_size
            if ev > 0:
                kv_cache[:ev].fill_(0xFF)
        meta = Xe2TurboQuantMetadata(
            seq_lens=torch.tensor([end], dtype=torch.int32, device=DEV),
            slot_mapping=slots,
            block_table=bt,
            query_start_loc=torch.tensor([0, qlen], dtype=torch.int32, device=DEV),
            num_actual_tokens=qlen,
            max_query_len=qlen,
            max_seq_len=end,
            is_prefill=True,
            num_decodes=0,
            num_decode_tokens=0,
            query_start_loc_cpu=torch.tensor([0, qlen], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([end], dtype=torch.int32),
            mm_prefix_range={0: mm_ranges} if mm_ranges else None,
        )
        o = impl.forward(
            layer, q_all[pos:end].reshape(qlen, -1), k_all[pos:end].reshape(qlen, -1),
            v_all[pos:end].reshape(qlen, -1), kv_cache, meta,
        ).view(qlen, hq, head_dim)
        assert torch.isfinite(o).all()
        outs.append(o)
        pos = end

    got = torch.cat(outs, dim=0)
    ref = _ref_attention(q_all, k_all, v_all, 1.0 / math.sqrt(head_dim),
                         sliding_window=sliding_window, mm_ranges=mm_ranges)
    cos = F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos >= 0.985, f"Chunked-LSE D={head_dim} swa={sliding_window} cos={cos:.5f}"


@pytest.mark.skipif(not HAS_XPU, reason="requires XPU")
@pytest.mark.parametrize("preset", ["turboquant_k8v4", "turboquant_4bit_nc"])
@pytest.mark.parametrize("head_dim", [256, 512])
def test_rotated_v_cuts_outlier_mse_and_improves_decode_cosine(monkeypatch, preset, head_dim):
    """Hadamard-rotated V eliminates outlier-channel range blowup at zero KV cost."""
    hq, hk, seq_len, block_size = 8, 2, 256, 16
    g = torch.Generator().manual_seed(7700 + head_dim)
    k = torch.randn((seq_len, hk, head_dim), generator=g).bfloat16().to(DEV)
    v = torch.randn((seq_len, hk, head_dim), generator=g).bfloat16().to(DEV)
    # Inject realistic transformer outlier channels (e.g. Gemma-4 / Qwen massive channels)
    v[:, :, 0] *= 25.0
    v[:, :, 17] *= -18.0
    q = torch.randn((1, hq, head_dim), generator=g).bfloat16().to(DEV)
    slots = torch.arange(seq_len, dtype=torch.int64, device=DEV)
    num_blocks = seq_len // block_size + 2
    bt = torch.arange(num_blocks, dtype=torch.int32, device=DEV).unsqueeze(0)
    ref = _ref_attention(q, k, v, 1.0 / math.sqrt(head_dim))

    def run_arm(rot_flag: str):
        monkeypatch.setenv("HF_INT4_G16_XE2_ROTATE_V", rot_flag)
        impl = Xe2TurboQuantAttentionImpl(
            num_heads=hq, head_size=head_dim, scale=1.0 / math.sqrt(head_dim),
            num_kv_heads=hk, sliding_window=None, kv_cache_dtype=preset,
        )
        assert impl._rotate_v is (rot_flag != "0")
        kv_cache = torch.zeros(
            (num_blocks, hk, block_size, impl.tq_config.slot_size_aligned),
            dtype=torch.uint8, device=DEV,
        )
        layer = torch.nn.Module()
        impl.do_kv_cache_update(layer, k.reshape(seq_len, -1), v.reshape(seq_len, -1), kv_cache, slots)
        # Measure V reconstruction MSE directly via _dequant_kv_slice
        _, v_deq = impl._dequant_kv_slice(
            kv_cache.transpose(1, 2), bt, 0, seq_len, layer._tq_centroids, layer._tq_Pi_half, torch.float32
        )
        # v_deq: (Hk, seq_len, D) -> (seq_len, Hk, D)
        v_rec = v_deq.transpose(0, 1)
        mse = F.mse_loss(v_rec.float(), v.float()).item()

        meta = Xe2TurboQuantMetadata(
            seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=DEV),
            slot_mapping=slots[-1:],
            block_table=bt,
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=DEV),
            num_actual_tokens=1,
            max_query_len=1,
            max_seq_len=seq_len,
            is_prefill=False,
            num_decodes=1,
            num_decode_tokens=1,
        )
        out = impl.forward(
            layer, q.reshape(1, -1), k[-1:].reshape(1, -1), v[-1:].reshape(1, -1), kv_cache, meta
        ).view(1, hq, head_dim)
        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        return mse, cos

    mse_unrot, cos_unrot = run_arm("0")
    mse_rot, cos_rot = run_arm("1")
    assert mse_unrot / max(mse_rot, 1e-12) >= 3.0, (
        f"{preset} D={head_dim}: rotated-V MSE {mse_rot:.6f} did not beat unrotated {mse_unrot:.6f} by >=3x"
    )
    assert cos_rot > cos_unrot, (
        f"{preset} D={head_dim}: rotated-V cos {cos_rot:.6f} did not beat unrotated {cos_unrot:.6f}"
    )


@pytest.mark.skipif(not HAS_XPU, reason="requires XPU")
@pytest.mark.parametrize("preset", ["turboquant_k8v4", "turboquant_4bit_nc"])
@pytest.mark.parametrize("head_dim,hq,hk,sliding_window,softcap,seq_len", [
    (128, 24, 4, None, 0.0, 1),       # G=6, seq=1 edge case
    (128, 32, 8, None, 0.0, 17),      # G=4, partial tile
    (128, 12, 1, None, 0.0, 97),      # G=12 > 8 (2 M-tiles path)
    (256, 16, 8, 256, 0.0, 640),      # G=2, SWA + evicted-block 0xFF poison
    (512, 16, 2, None, 30.0, 1024),   # Gemma-4 D=512, G=8, softcap=30.0
])
def test_xmx_tq_decode_matches_triton_and_respects_swa_poison(
    monkeypatch, preset, head_dim, hq, hk, sliding_window, softcap, seq_len
):
    """Native Xe2 XMX FP16-DPAS decode matches Triton (< 3e-3) and never reads evicted SWA blocks."""
    block_size = 64
    num_blocks = (seq_len + block_size - 1) // block_size + 2
    monkeypatch.setenv("HF_INT4_G16_XMX_TQ_DECODE", "0")
    impl_tri = Xe2TurboQuantAttentionImpl(
        num_heads=hq, head_size=head_dim, scale=1.0 / math.sqrt(head_dim),
        num_kv_heads=hk, sliding_window=sliding_window, kv_cache_dtype=preset,
        logits_soft_cap=softcap if softcap > 0 else None,
    )
    monkeypatch.setenv("HF_INT4_G16_XMX_TQ_DECODE", "1")
    impl_xmx = Xe2TurboQuantAttentionImpl(
        num_heads=hq, head_size=head_dim, scale=1.0 / math.sqrt(head_dim),
        num_kv_heads=hk, sliding_window=sliding_window, kv_cache_dtype=preset,
        logits_soft_cap=softcap if softcap > 0 else None,
    )
    kv_cache = torch.zeros(
        (num_blocks, hk, block_size, impl_xmx.tq_config.slot_size_aligned),
        dtype=torch.uint8, device=DEV,
    )
    assert impl_xmx._can_xmx_tq_decode(
        torch.empty((1, hq, head_dim), dtype=torch.bfloat16, device=DEV),
        kv_cache.transpose(1, 2),
    )
    layer = torch.nn.Module()
    g = torch.Generator().manual_seed(9100 + head_dim + seq_len + hq)
    k = torch.randn((seq_len, hk, head_dim), generator=g).bfloat16().to(DEV)
    v = torch.randn((seq_len, hk, head_dim), generator=g).bfloat16().to(DEV)
    q = torch.randn((1, hq, head_dim), generator=g).bfloat16().to(DEV)
    slots = torch.arange(seq_len, dtype=torch.int64, device=DEV)
    impl_xmx.do_kv_cache_update(layer, k.reshape(seq_len, -1), v.reshape(seq_len, -1), kv_cache, slots)

    bt = torch.arange(num_blocks, dtype=torch.int32, device=DEV).unsqueeze(0)
    if sliding_window is not None:
        evicted_blocks = (seq_len - sliding_window) // block_size
        assert evicted_blocks >= 4
        kv_cache[:evicted_blocks].fill_(0xFF)
        bt[0, :evicted_blocks] = 0

    meta = Xe2TurboQuantMetadata(
        seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=DEV),
        slot_mapping=slots[-1:],
        block_table=bt,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=DEV),
        num_actual_tokens=1,
        max_query_len=1,
        max_seq_len=seq_len,
        is_prefill=False,
        num_decodes=1,
        num_decode_tokens=1,
    )
    o_tri = impl_tri.forward(layer, q.reshape(1, -1), k[-1:].reshape(1, -1), v[-1:].reshape(1, -1), kv_cache, meta).float()
    o_xmx = impl_xmx.forward(layer, q.reshape(1, -1), k[-1:].reshape(1, -1), v[-1:].reshape(1, -1), kv_cache, meta).float()
    assert torch.isfinite(o_xmx).all()
    rel = ((o_xmx - o_tri).norm() / o_tri.norm().clamp_min(1e-8)).item()
    assert rel < 3e-3, f"{preset} D={head_dim} G={hq//hk} sl={seq_len} rel={rel:.4e}"


@pytest.mark.skipif(not HAS_XPU, reason="requires XPU")
def test_xmx_tq_decode_3bit_fails_closed_to_triton(monkeypatch):
    """Unsupported 3-bit KV presets fail closed from XMX decode back to Triton cleanly."""
    monkeypatch.setenv("HF_INT4_G16_XMX_TQ_DECODE", "1")
    hq, hk, d, seq_len, bs = 8, 2, 128, 128, 16
    impl = Xe2TurboQuantAttentionImpl(
        num_heads=hq, head_size=d, scale=1.0 / math.sqrt(d),
        num_kv_heads=hk, kv_cache_dtype="turboquant_3bit_nc",
    )
    nb = seq_len // bs + 2
    kv = torch.zeros((nb, hk, bs, impl.tq_config.slot_size_aligned), dtype=torch.uint8, device=DEV)
    assert impl._can_xmx_tq_decode(
        torch.empty((1, hq, d), dtype=torch.bfloat16, device=DEV),
        kv.transpose(1, 2),
    ) is False
    layer = torch.nn.Module()
    g = torch.Generator().manual_seed(9200)
    k = torch.randn((seq_len, hk, d), generator=g).bfloat16().to(DEV)
    v = torch.randn((seq_len, hk, d), generator=g).bfloat16().to(DEV)
    q = torch.randn((1, hq, d), generator=g).bfloat16().to(DEV)
    slots = torch.arange(seq_len, dtype=torch.int64, device=DEV)
    impl.do_kv_cache_update(layer, k.reshape(seq_len, -1), v.reshape(seq_len, -1), kv, slots)
    bt = torch.arange(nb, dtype=torch.int32, device=DEV).unsqueeze(0)
    meta = Xe2TurboQuantMetadata(
        seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=DEV),
        slot_mapping=slots[-1:], block_table=bt,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=DEV),
        num_actual_tokens=1, max_query_len=1, max_seq_len=seq_len,
        is_prefill=False, num_decodes=1, num_decode_tokens=1,
    )
    out = impl.forward(layer, q.reshape(1, -1), k[-1:].reshape(1, -1), v[-1:].reshape(1, -1), kv, meta).view(1, hq, d)
    ref = _ref_attention(q, k, v, 1.0 / math.sqrt(d))
    assert F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item() >= 0.945


@pytest.mark.skipif(not HAS_XPU, reason="requires XPU")
def test_xmx_tq_decode_d512_32k_parity(monkeypatch):
    """Gemma-4 D=512 G=8 32K decode parity (< 3e-3 vs Triton)."""
    hq, hk, d, sl, bs = 16, 2, 512, 32768, 64
    nb = (sl + bs - 1) // bs + 2
    monkeypatch.setenv("HF_INT4_G16_XMX_TQ_DECODE", "0")
    impl_tri = Xe2TurboQuantAttentionImpl(hq, d, 1.0 / math.sqrt(d), hk, kv_cache_dtype="turboquant_k8v4")
    monkeypatch.setenv("HF_INT4_G16_XMX_TQ_DECODE", "1")
    impl_xmx = Xe2TurboQuantAttentionImpl(hq, d, 1.0 / math.sqrt(d), hk, kv_cache_dtype="turboquant_k8v4")
    kv = torch.zeros((nb, hk, bs, impl_xmx.tq_config.slot_size_aligned), dtype=torch.uint8, device=DEV)
    layer = torch.nn.Module()
    g = torch.Generator().manual_seed(9300)
    k_seed = torch.randn((512, hk, d), generator=g).bfloat16().to(DEV)
    v_seed = torch.randn((512, hk, d), generator=g).bfloat16().to(DEV)
    impl_xmx.do_kv_cache_update(layer, k_seed.reshape(512, -1), v_seed.reshape(512, -1), kv, torch.arange(512, dtype=torch.int64, device=DEV))
    sb = 512 // bs
    for b0 in range(sb, nb, sb):
        b1 = min(b0 + sb, nb)
        kv[b0:b1].copy_(kv[:b1 - b0])
    q = torch.randn((1, hq, d), generator=g).bfloat16().to(DEV)
    bt = torch.arange(nb, dtype=torch.int32, device=DEV).unsqueeze(0)
    meta = Xe2TurboQuantMetadata(
        seq_lens=torch.tensor([sl], dtype=torch.int32, device=DEV),
        slot_mapping=torch.tensor([sl - 1], dtype=torch.int64, device=DEV),
        block_table=bt, query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=DEV),
        num_actual_tokens=1, max_query_len=1, max_seq_len=sl,
        is_prefill=False, num_decodes=1, num_decode_tokens=1,
    )
    o_tri = impl_tri.forward(layer, q.reshape(1, -1), k_seed[-1:].reshape(1, -1), v_seed[-1:].reshape(1, -1), kv, meta).float()
    o_xmx = impl_xmx.forward(layer, q.reshape(1, -1), k_seed[-1:].reshape(1, -1), v_seed[-1:].reshape(1, -1), kv, meta).float()
    rel = ((o_xmx - o_tri).norm() / o_tri.norm().clamp_min(1e-8)).item()
    assert rel < 3e-3, f"D=512 32K XMX vs Triton rel={rel:.4e}"


@pytest.mark.skipif(not HAS_XPU, reason="requires XPU")
@pytest.mark.parametrize("softcap", [0.0, 30.0])
def test_fast_prefill_matches_eager_d512_continuation(monkeypatch, softcap):
    """Fast native BF16+L0 continuation prefill matches eager FP32 path on D=512 with non-pow2 tails."""
    hq, hk, d, past, q_len, bs = 16, 2, 512, 512, 300, 64
    seq_len = past + q_len
    nb = (seq_len + bs - 1) // bs + 2
    impl = Xe2TurboQuantAttentionImpl(
        hq, d, 1.0 / math.sqrt(d), hk, kv_cache_dtype="turboquant_k8v4",
        logits_soft_cap=softcap if softcap > 0 else None,
    )
    impl._chunk_kv = 256
    kv = torch.zeros((nb, hk, bs, impl.tq_config.slot_size_aligned), dtype=torch.uint8, device=DEV)
    layer = torch.nn.Module()
    g = torch.Generator().manual_seed(9400 + int(softcap))
    k_p = torch.randn((past, hk, d), generator=g).bfloat16().to(DEV)
    v_p = torch.randn((past, hk, d), generator=g).bfloat16().to(DEV)
    impl.do_kv_cache_update(layer, k_p.reshape(past, -1), v_p.reshape(past, -1), kv, torch.arange(past, dtype=torch.int64, device=DEV))
    q_c = torch.randn((q_len, hq, d), generator=g).bfloat16().to(DEV)
    k_c = torch.randn((q_len, hk, d), generator=g).bfloat16().to(DEV)
    v_c = torch.randn((q_len, hk, d), generator=g).bfloat16().to(DEV)
    slots = torch.arange(past, seq_len, dtype=torch.int64, device=DEV)
    bt = torch.arange(nb, dtype=torch.int32, device=DEV).unsqueeze(0)
    meta = Xe2TurboQuantMetadata(
        seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=DEV),
        slot_mapping=slots, block_table=bt,
        query_start_loc=torch.tensor([0, q_len], dtype=torch.int32, device=DEV),
        num_actual_tokens=q_len, max_query_len=q_len, max_seq_len=seq_len,
        is_prefill=True, num_decodes=0, num_decode_tokens=0,
        query_start_loc_cpu=torch.tensor([0, q_len], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([seq_len], dtype=torch.int32),
    )
    monkeypatch.setenv("HF_INT4_G16_XE2_Q_TILE", "128")
    monkeypatch.setenv("HF_INT4_G16_XE2_FAST_PREFILL", "0")
    out_eager = impl.forward(layer, q_c.reshape(q_len, -1), k_c.reshape(q_len, -1), v_c.reshape(q_len, -1), kv, meta).float()
    monkeypatch.setenv("HF_INT4_G16_XE2_FAST_PREFILL", "1")
    out_fast = impl.forward(layer, q_c.reshape(q_len, -1), k_c.reshape(q_len, -1), v_c.reshape(q_len, -1), kv, meta).float()
    assert torch.isfinite(out_fast).all()
    rel = ((out_fast - out_eager).norm() / out_eager.norm().clamp_min(1e-8)).item()
    assert rel < 3.5e-3, f"Fast prefill D=512 softcap={softcap} rel={rel:.4e}"


@pytest.mark.skipif(not HAS_XPU, reason="requires XPU")
@pytest.mark.parametrize("preset", ["turboquant_k8v4", "turboquant_4bit_nc"])
@pytest.mark.parametrize("head_dim,hq,hk,sliding_window,softcap", [
    (512, 16, 2, None, 30.0),   # Gemma-4 full-attention layer
    (256, 16, 8, 256, 0.0),     # Gemma-4 SWA layer
    (128, 40, 8, None, 0.0),    # Qwen-style GQA G=5
])
def test_xmx_tq_decode_batched_sequences_match_fp32_reference(
    monkeypatch, preset, head_dim, hq, hk, sliding_window, softcap
):
    """vLLM decodes many requests in one call. Each row must use only its own
    blocks and length: compare every sequence against an FP32 reference over the
    same dequantized cache, and against the Triton decode."""
    lens = [1, 300, 77, 1100]
    block_size = 64
    blocks_per = [(n + block_size - 1) // block_size for n in lens]
    num_blocks = sum(blocks_per) + 1
    max_blocks = max(blocks_per)
    g = torch.Generator().manual_seed(4242 + head_dim + hq)
    kv_layout = None
    outs = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("HF_INT4_G16_XMX_TQ_DECODE", flag)
        impl = Xe2TurboQuantAttentionImpl(
            num_heads=hq, head_size=head_dim, scale=1.0 / math.sqrt(head_dim),
            num_kv_heads=hk, sliding_window=sliding_window, kv_cache_dtype=preset,
            logits_soft_cap=softcap if softcap > 0 else None,
        )
        if kv_layout is None:
            kv_cache = torch.zeros((num_blocks, hk, block_size, impl.tq_config.slot_size_aligned),
                                   dtype=torch.uint8, device=DEV)
            layer = torch.nn.Module()
            # Interleave block ownership so a row that reads a neighbour's block is caught.
            order = torch.randperm(num_blocks - 1, generator=g) + 1
            bt = torch.zeros((len(lens), max_blocks), dtype=torch.int32)
            seqs, cursor = [], 0
            for i, n in enumerate(lens):
                own = order[cursor:cursor + blocks_per[i]]
                cursor += blocks_per[i]
                bt[i, :blocks_per[i]] = own.to(torch.int32)
                k = torch.randn((n, hk, head_dim), generator=g).bfloat16().to(DEV)
                v = torch.randn((n, hk, head_dim), generator=g).bfloat16().to(DEV)
                pos = torch.arange(n)
                slots = (own[pos // block_size] * block_size + pos % block_size).to(torch.int64).to(DEV)
                impl.do_kv_cache_update(layer, k.reshape(n, -1), v.reshape(n, -1), kv_cache, slots)
                seqs.append((k, v, slots))
            bt = bt.to(DEV)
            q = torch.randn((len(lens), hq, head_dim), generator=g).bfloat16().to(DEV)
            kv_layout = (kv_cache, layer, bt, q, seqs)
        kv_cache, layer, bt, q, seqs = kv_layout
        meta = Xe2TurboQuantMetadata(
            seq_lens=torch.tensor(lens, dtype=torch.int32, device=DEV),
            slot_mapping=torch.stack([s[2][-1] for s in seqs]),
            block_table=bt,
            query_start_loc=torch.arange(len(lens) + 1, dtype=torch.int32, device=DEV),
            num_actual_tokens=len(lens),
            max_query_len=1,
            max_seq_len=max(lens),
            is_prefill=False,
            num_decodes=len(lens),
            num_decode_tokens=len(lens),
        )
        assert impl._xmx_tq_decode is (flag == "1")
        outs[flag] = impl.forward(
            layer, q.reshape(len(lens), -1),
            torch.stack([s[0][-1] for s in seqs]).reshape(len(lens), -1),
            torch.stack([s[1][-1] for s in seqs]).reshape(len(lens), -1),
            kv_cache, meta,
        ).view(len(lens), hq, head_dim).float()
    for i, (k, v, _) in enumerate(seqs):
        ref = _ref_attention(q[i:i + 1], k, v, 1.0 / math.sqrt(head_dim),
                             sliding_window=sliding_window, softcap=softcap)[0].float()
        rel_x = ((outs["1"][i] - outs["0"][i]).norm() / outs["0"][i].norm()).item()
        cos_ref = F.cosine_similarity(outs["1"][i].flatten(), ref.flatten(), dim=0).item()
        assert rel_x < 3e-3, f"{preset} D={head_dim} row {i} len={lens[i]} xmx vs triton rel={rel_x:.3e}"
        assert cos_ref > 0.98, f"{preset} D={head_dim} row {i} len={lens[i]} cos vs fp32 ref={cos_ref:.4f}"


def test_mm_ranges_are_inclusive_like_vllm():
    """vLLM builds (offset, offset + length - 1); the last image token must see the first and back."""
    from hf_int4_g16_xpu.attn_xe2 import _prefill_visibility

    pos = torch.arange(0, 8, dtype=torch.int32)
    vis = _prefill_visibility(pos, pos, None, [(2, 5)])
    assert bool(vis[2, 5]) and bool(vis[5, 2])      # both ends of the range are inside it
    assert not bool(vis[2, 6])                      # one past the end stays causal
    assert not bool(_prefill_visibility(pos, pos, None, [(3, 3)])[3, 4])  # start == end is empty
    # Gemma-4 rule: the window bounds a pair even inside one range.
    win = _prefill_visibility(pos, pos, 2, [(0, 7)])
    assert bool(win[0, 7]) and not bool(win[7, 0])


def test_attention_sinks_are_refused_not_dropped():
    with pytest.raises(NotImplementedError, match="HF_INT4_G16_XE2_TQ_ATTN=0"):
        Xe2TurboQuantAttentionImpl(
            num_heads=8, head_size=128, scale=1.0, num_kv_heads=2,
            kv_cache_dtype="turboquant_k8v4", sinks=torch.zeros(8),
        )


@pytest.mark.skipif(not HAS_XPU, reason="requires XPU")
def test_mixed_fresh_and_continuation_prefill_batch_reads_the_cached_prefix():
    """Request 0 is a fresh 256-token prompt; request 1 continues after 128 cached tokens to the same
    length, so max_query_len == max_seq_len although request 1 has a cached prefix."""
    hq, hk, d, bs = 8, 2, 128, 16
    l0, past1, q1 = 256, 128, 128
    scale = 1.0 / math.sqrt(d)
    impl = Xe2TurboQuantAttentionImpl(
        num_heads=hq, head_size=d, scale=scale, num_kv_heads=hk, kv_cache_dtype="turboquant_k8v4",
    )
    per_req = l0 // bs + 1
    kv_cache = torch.zeros((2 * per_req, hk, bs, impl.tq_config.slot_size_aligned), dtype=torch.uint8, device=DEV)
    bt = torch.arange(2 * per_req, dtype=torch.int32, device=DEV).view(2, per_req)
    layer = torch.nn.Module()
    g = torch.Generator().manual_seed(9100)

    def rnd(n, h):
        return torch.randn((n, h, d), generator=g).bfloat16().to(DEV)

    q0, k0, v0 = rnd(l0, hq), rnd(l0, hk), rnd(l0, hk)
    qa, ka, va = rnd(past1 + q1, hq), rnd(past1 + q1, hk), rnd(past1 + q1, hk)
    base1 = per_req * bs
    prefix_slots = torch.arange(base1, base1 + past1, dtype=torch.int64, device=DEV)
    impl.do_kv_cache_update(layer, ka[:past1].reshape(past1, -1), va[:past1].reshape(past1, -1), kv_cache, prefix_slots)

    n = l0 + q1
    q = torch.cat([q0, qa[past1:]]).reshape(n, -1)
    k = torch.cat([k0, ka[past1:]]).reshape(n, -1)
    v = torch.cat([v0, va[past1:]]).reshape(n, -1)
    slots = torch.cat([
        torch.arange(0, l0, dtype=torch.int64, device=DEV),
        torch.arange(base1 + past1, base1 + past1 + q1, dtype=torch.int64, device=DEV),
    ])
    impl.do_kv_cache_update(layer, k, v, kv_cache, slots)
    meta = Xe2TurboQuantMetadata(
        seq_lens=torch.tensor([l0, past1 + q1], dtype=torch.int32, device=DEV),
        slot_mapping=slots,
        block_table=bt,
        query_start_loc=torch.tensor([0, l0, n], dtype=torch.int32, device=DEV),
        num_actual_tokens=n,
        max_query_len=l0,
        max_seq_len=l0,
        is_prefill=True,
        num_decodes=0,
        num_decode_tokens=0,
        query_start_loc_cpu=torch.tensor([0, l0, n], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([l0, past1 + q1], dtype=torch.int32),
    )
    out = impl.forward(layer, q, k, v, kv_cache, meta).view(n, hq, d)
    ref0 = _ref_attention(q0, k0, v0, scale)
    ref1 = _ref_attention(qa[past1:], ka, va, scale)
    for got, ref, name in ((out[:l0], ref0, "fresh"), (out[l0:], ref1, "continuation")):
        cos = F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos >= 0.985, f"{name} request cos={cos:.5f}"
