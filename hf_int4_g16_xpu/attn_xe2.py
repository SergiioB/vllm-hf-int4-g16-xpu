"""Xe2-hardened TurboQuant attention backend for Intel Arc XPU.

Registered out-of-tree via ``vllm.general_plugins`` (overriding
``AttentionBackendEnum.TURBOQUANT`` on XPU unless ``HF_INT4_G16_XE2_TQ_ATTN=0``).

Fixes four gaps in stock vLLM 0.31.0 ``TurboQuantAttentionBackend`` that blocked
max-context serving across Qwen3.8-27B, Nanbeige4.3-33B, and Gemma-4-26B-A4B:

1. **Sliding-window & multimodal prefix-LM support** (``supports_sliding_window``,
   ``supports_mm_prefix``): enables TurboQuant KV compression on hybrid SWA +
   full-attention models like Gemma-4-26B-A4B (25 SWA D=256 + 5 full D=512),
   with exact token-level window masking in both prefill and decode and zero
   reads of blocks evicted by ``SlidingWindowManager``.
2. **Bounded Chunked-LSE continuation prefill**: dequantizes cached prefix KV
   in fixed ``CHUNK_KV`` windows (<= 32 MiB workspace) rather than reserving
   ``2 * (1, Hk, max_model_len, D)`` (which wastes 1-4 GiB at 256K-512K).
3. **Full ``head_dim=512`` & ``logits_soft_cap`` support**: XPU FlashAttention
   caps head_dim at 256; our tiled XMX matmul + online-LSE prefill handles
   ``D=128/256/512``, GQA, causal, SWA, ``mm_prefix``, and ``softcap``.
4. **O(1) SWA decode**: sliding-window layers scan only the active
   ``[max(0, seq_len - window), seq_len)`` window regardless of total context.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, ClassVar

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import round_up
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    AttentionLayer,
    AttentionType,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func
from vllm.v1.attention.backends.turboquant_attn import (
    _HAS_FLASH_ATTN,
    TurboQuantAttentionBackend,
    TurboQuantAttentionImpl,
    TurboQuantMetadata,
    TurboQuantMetadataBuilder,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.attention.ops.triton_decode_attention import _fwd_kernel_stage2
from vllm.v1.attention.ops.triton_turboquant_decode import (
    _tq_full_dequant_kv,
    _use_fp8_e4b15,
)
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

from . import native_l0

logger = init_logger("vllm.hf_int4_g16_xpu.attn_xe2")

# Fixed chunk sizes keep continuation scratch bounded (<= 32 MiB even at 512K).
_CHUNK_KV_MAX_D256 = 4096
_CHUNK_KV_D512 = 4096
_Q_TILE = 256


def _chunk_kv_for_head_dim(head_dim: int) -> int:
    return _CHUNK_KV_D512 if head_dim > 256 else _CHUNK_KV_MAX_D256


def _normalize_sliding_window(sliding_window: int | tuple[int, int] | None) -> int | None:
    if sliding_window is None:
        return None
    if isinstance(sliding_window, tuple):
        left = int(sliding_window[0])
        return left + 1 if left >= 0 else None
    val = int(sliding_window)
    return val if val > 0 else None


@triton.jit
def _tq_decode_stage1_xe2(
    Q_rot_ptr,
    KV_cache_ptr,
    Block_table_ptr,
    Seq_lens_ptr,
    Centroids_ptr,
    Mid_o_ptr,
    stride_qb,
    stride_qh,
    stride_cache_block,
    stride_cache_pos,
    stride_cache_head,
    stride_bt_b,
    stride_mid_b,
    stride_mid_h,
    stride_mid_s,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_KV_SPLITS: tl.constexpr,
    KV_GROUP_SIZE: tl.constexpr,
    MSE_BITS: tl.constexpr,
    MSE_BYTES: tl.constexpr,
    KPS: tl.constexpr,
    VQB: tl.constexpr,
    VAL_DATA_BYTES: tl.constexpr,
    ATTN_SCALE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    KEY_FP8: tl.constexpr,
    NORM_CORRECTION: tl.constexpr = 0,
    FP8_E4B15: tl.constexpr = 0,
    SLIDING_WINDOW: tl.constexpr = 0,
    SOFTCAP: tl.constexpr = 0.0,
):
    bid = tl.program_id(0)
    hid = tl.program_id(1)
    sid = tl.program_id(2)

    kv_head = hid // KV_GROUP_SIZE
    seq_len = tl.load(Seq_lens_ptr + bid)

    if SLIDING_WINDOW > 0:
        win_start = tl.maximum(0, seq_len - SLIDING_WINDOW)
    else:
        win_start = 0
    eff_len = seq_len - win_start
    split_len = tl.cdiv(eff_len, NUM_KV_SPLITS)
    split_start = win_start + split_len * sid
    split_end = tl.minimum(split_start + split_len, seq_len)

    if split_start >= split_end:
        return

    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < HEAD_DIM
    kv_range = tl.arange(0, BLOCK_KV)

    q_base = bid * stride_qb + hid * stride_qh
    q_rot = tl.load(Q_rot_ptr + q_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)

    if not KEY_FP8:
        mse_bit_off = d_offs * MSE_BITS
        mse_byte_idx = mse_bit_off // 8
        mse_bit_shift = mse_bit_off % 8
        mse_mask = (1 << MSE_BITS) - 1

    if VQB == 3:
        val_bit_off = d_offs * 3
        val_byte_idx = val_bit_off // 8
        val_bit_shift = val_bit_off % 8

    m_prev = -float("inf")
    l_prev = 0.0
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    bt_base = bid * stride_bt_b

    for start_n in range(split_start, split_end, BLOCK_KV):
        kv_offs = start_n + kv_range
        kv_mask = kv_offs < split_end

        page_idx = kv_offs // BLOCK_SIZE
        page_off = kv_offs % BLOCK_SIZE
        block_nums = tl.load(
            Block_table_ptr + bt_base + page_idx, mask=kv_mask, other=0
        ).to(tl.int64)

        slot_bases = (
            block_nums * stride_cache_block
            + page_off.to(tl.int64) * stride_cache_pos
            + tl.cast(kv_head, tl.int64) * stride_cache_head
        )

        if KEY_FP8:
            k_addrs = slot_bases[:, None] + d_offs[None, :]
            k_raw = tl.load(
                KV_cache_ptr + k_addrs, mask=kv_mask[:, None] & d_mask[None, :], other=0
            )
            if FP8_E4B15:
                k_float = k_raw.to(tl.float8e4b15, bitcast=True).to(tl.float32)
            else:
                k_float = k_raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            scores = (
                tl.sum(tl.where(d_mask[None, :], q_rot[None, :] * k_float, 0.0), axis=1)
                * ATTN_SCALE
            )
        else:
            mse_addrs0 = slot_bases[:, None] + mse_byte_idx[None, :]
            mse_raw0 = tl.load(
                KV_cache_ptr + mse_addrs0,
                mask=kv_mask[:, None] & d_mask[None, :],
                other=0,
            ).to(tl.int32)
            mse_raw1 = tl.load(
                KV_cache_ptr + mse_addrs0 + 1,
                mask=kv_mask[:, None] & d_mask[None, :],
                other=0,
            ).to(tl.int32)
            raw16 = mse_raw0 | (mse_raw1 << 8)
            mse_idx = (raw16 >> mse_bit_shift[None, :]) & mse_mask
            c_vals = tl.load(
                Centroids_ptr + mse_idx,
                mask=kv_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            if NORM_CORRECTION:
                c_norm_sq = tl.sum(
                    tl.where(d_mask[None, :], c_vals * c_vals, 0.0), axis=1
                )
                c_inv_norm = 1.0 / tl.sqrt(c_norm_sq + 1e-16)
                c_vals = c_vals * c_inv_norm[:, None]
            term1 = tl.sum(
                tl.where(d_mask[None, :], q_rot[None, :] * c_vals, 0.0), axis=1
            )
            norm_bases = slot_bases + MSE_BYTES
            n_lo = tl.load(KV_cache_ptr + norm_bases, mask=kv_mask, other=0).to(
                tl.uint16
            )
            n_hi = tl.load(KV_cache_ptr + norm_bases + 1, mask=kv_mask, other=0).to(
                tl.uint16
            )
            vec_norms = (n_lo | (n_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
            scores = vec_norms * term1 * ATTN_SCALE

        if SOFTCAP > 0.0:
            x = scores / SOFTCAP
            sgn = tl.where(x >= 0.0, 1.0, -1.0)
            ex = tl.exp(-2.0 * tl.abs(x))
            scores = SOFTCAP * sgn * (1.0 - ex) / (1.0 + ex)

        scores = tl.where(kv_mask, scores, -float("inf"))

        n_e_max = tl.maximum(tl.max(scores, 0), m_prev)
        re_scale = tl.exp(m_prev - n_e_max)
        p = tl.exp(scores - n_e_max)

        val_bases = slot_bases + KPS
        if VQB == 3:
            val_addrs0 = val_bases[:, None] + val_byte_idx[None, :]
            val_raw0 = tl.load(
                KV_cache_ptr + val_addrs0,
                mask=kv_mask[:, None] & d_mask[None, :],
                other=0,
            ).to(tl.int32)
            val_raw1 = tl.load(
                KV_cache_ptr + val_addrs0 + 1,
                mask=kv_mask[:, None] & d_mask[None, :],
                other=0,
            ).to(tl.int32)
            raw16 = val_raw0 | (val_raw1 << 8)
            v_idx = ((raw16 >> val_bit_shift[None, :]) & 0x7).to(tl.float32)
        else:
            vb_idx = d_offs // 2
            vb_shift = (d_offs % 2) * 4
            val_addrs = val_bases[:, None] + vb_idx[None, :]
            val_raw = tl.load(
                KV_cache_ptr + val_addrs,
                mask=kv_mask[:, None] & d_mask[None, :],
                other=0,
            ).to(tl.int32)
            v_idx = ((val_raw >> vb_shift[None, :]) & 0xF).to(tl.float32)

        sc_bases = val_bases + VAL_DATA_BYTES
        sc_lo = tl.load(KV_cache_ptr + sc_bases, mask=kv_mask, other=0).to(tl.uint16)
        sc_hi = tl.load(KV_cache_ptr + sc_bases + 1, mask=kv_mask, other=0).to(
            tl.uint16
        )
        v_scales = (sc_lo | (sc_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        zr_lo = tl.load(KV_cache_ptr + sc_bases + 2, mask=kv_mask, other=0).to(
            tl.uint16
        )
        zr_hi = tl.load(KV_cache_ptr + sc_bases + 3, mask=kv_mask, other=0).to(
            tl.uint16
        )
        v_zeros = (zr_lo | (zr_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        values = v_idx * v_scales[:, None] + v_zeros[:, None]

        acc = acc * re_scale + tl.sum(p[:, None] * values, 0)
        l_prev = l_prev * re_scale + tl.sum(p, 0)
        m_prev = n_e_max

    out_base = bid * stride_mid_b + hid * stride_mid_h + sid * stride_mid_s
    safe_l = tl.where(l_prev > 0.0, l_prev, 1.0)
    tl.store(Mid_o_ptr + out_base + d_offs, acc / safe_l, mask=d_mask)
    lse = m_prev + tl.log(safe_l)
    tl.store(Mid_o_ptr + out_base + HEAD_DIM, lse)


def xe2_turboquant_decode_attention(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    Pi: torch.Tensor,
    centroids: torch.Tensor,
    scale: float,
    mse_bits: int,
    key_packed_size: int,
    value_quant_bits: int,
    key_fp8: bool = False,
    norm_correction: bool = False,
    PiT: torch.Tensor | None = None,
    mid_o_buf: torch.Tensor | None = None,
    output_buf: torch.Tensor | None = None,
    lse_buf: torch.Tensor | None = None,
    max_num_kv_splits: int = 32,
    sliding_window: int | None = None,
    logits_soft_cap: float = 0.0,
) -> torch.Tensor:
    """Split-KV TurboQuant decode with exact sliding-window and softcap support."""
    B, Hq, D = query.shape
    num_blocks, block_size, Hk, _ = kv_cache.shape
    kv_group_size = Hq // Hk
    BLOCK_D = triton.next_power_of_2(D)
    mse_bytes = D if key_fp8 else math.ceil(D * mse_bits / 8)
    val_data_bytes = math.ceil(D * value_quant_bits / 8)
    win = int(sliding_window) if sliding_window else 0

    if key_fp8:
        q_rot = query.float().contiguous()
    else:
        proj = PiT if PiT is not None else Pi.T
        q_rot = (query.float() @ proj).contiguous()

    num_kv_splits = min(max_num_kv_splits, 16 if (win > 0 and win <= 2048) else max_num_kv_splits)
    if mid_o_buf is None or mid_o_buf.shape[:3] != (B, Hq, num_kv_splits) or mid_o_buf.shape[3] != D + 1:
        mid_o = torch.empty((B, Hq, num_kv_splits, D + 1), dtype=torch.float32, device=query.device)
    else:
        mid_o = mid_o_buf
    if output_buf is None or output_buf.shape != (B, Hq, D):
        output = torch.empty((B, Hq, D), dtype=query.dtype, device=query.device)
    else:
        output = output_buf
    if lse_buf is None or lse_buf.shape != (B, Hq):
        lse = torch.empty((B, Hq), dtype=torch.float32, device=query.device)
    else:
        lse = lse_buf

    _tq_decode_stage1_xe2[(B, Hq, num_kv_splits)](
        q_rot,
        kv_cache,
        block_table,
        seq_lens,
        centroids,
        mid_o,
        q_rot.stride(0),
        q_rot.stride(1),
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_cache.stride(2),
        block_table.stride(0),
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        NUM_KV_HEADS=Hk,
        HEAD_DIM=D,
        BLOCK_SIZE=block_size,
        NUM_KV_SPLITS=num_kv_splits,
        KV_GROUP_SIZE=kv_group_size,
        MSE_BITS=mse_bits,
        MSE_BYTES=mse_bytes,
        KPS=key_packed_size,
        VQB=value_quant_bits,
        VAL_DATA_BYTES=val_data_bytes,
        ATTN_SCALE=float(scale),
        BLOCK_D=BLOCK_D,
        BLOCK_KV=16,
        KEY_FP8=1 if key_fp8 else 0,
        NORM_CORRECTION=1 if norm_correction else 0,
        FP8_E4B15=_use_fp8_e4b15(query.device.index or 0),
        SLIDING_WINDOW=win,
        SOFTCAP=float(logits_soft_cap or 0.0),
    )

    stage2_lens = torch.clamp(seq_lens, max=win) if win > 0 else seq_lens
    _fwd_kernel_stage2[(B, Hq)](
        mid_o,
        output,
        lse,
        stage2_lens,
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        output.stride(0),
        output.stride(1),
        lse.stride(0),
        NUM_KV_SPLITS=num_kv_splits,
        BLOCK_DV=BLOCK_D,
        Lv=D,
        OUTPUT_FP16=1 if query.dtype == torch.float16 else 0,
        num_warps=4,
        num_stages=2,
    )
    return output


def _update_gqa_lse_unmasked(
    q_fold: torch.Tensor,          # (Hk, rep, qt, D) bf16/fp16 (contiguous)
    k_c: torch.Tensor,             # (Hk, kt, D) bf16/fp16
    v_c: torch.Tensor,             # (Hk, kt, D) bf16/fp16
    scale: float,
    softcap: float,
    o_acc: torch.Tensor,           # (Hk, rep, qt, D) fp32 (in-place updated, contiguous)
    m_acc: torch.Tensor,           # (Hk, rep, qt, 1) fp32 (in-place updated, contiguous)
    l_acc: torch.Tensor,           # (Hk, rep, qt, 1) fp32 (in-place updated, contiguous)
    scores_buf: torch.Tensor | None = None,
    oc_buf: torch.Tensor | None = None,
    causal_qt: int = 0,
    causal_base: int = 0,
) -> None:
    """Zero-repeat_interleave GQA-folded XMX tile for visible prefix & causal self chunks."""
    Hk, rep, qt, D = q_fold.shape
    kt = k_c.shape[1]
    qg = q_fold.reshape(Hk, rep * qt, D)
    if (
        q_fold.is_xpu
        and q_fold.dtype in (torch.bfloat16, torch.float16)
        and o_acc.is_contiguous()
        and m_acc.is_contiguous()
        and l_acc.is_contiguous()
        and os.environ.get("HF_INT4_G16_XE2_FAST_PREFILL", "1") != "0"
    ):
        # Keep scores in BF16/FP16 (half DRAM/L2 traffic) in reusable scratch (zero malloc churn),
        # and fuse scale+softcap+optional causal mask+softmax and online-LSE merge into 2 native L0 kernels.
        n_sc = Hk * rep * qt * kt
        if scores_buf is not None and scores_buf.numel() >= n_sc:
            scores = scores_buf[:n_sc].view(Hk, rep * qt, kt)
            torch.bmm(qg, k_c.transpose(-1, -2), out=scores)
        else:
            scores = torch.bmm(qg, k_c.transpose(-1, -2))
        cm, lc = native_l0.tq_row_softmax_inplace_native(
            scores, scale, softcap, causal_qt, causal_base
        )
        n_oc = Hk * rep * qt * D
        if oc_buf is not None and oc_buf.numel() >= n_oc:
            oc = oc_buf[:n_oc].view(Hk, rep * qt, D)
            torch.bmm(scores, v_c, out=oc)
        else:
            oc = torch.bmm(scores, v_c)
        native_l0.tq_lse_merge_inplace_native(oc, cm, lc, o_acc, m_acc, l_acc)
        return

    scores = torch.matmul(qg, k_c.transpose(-1, -2)).float().mul_(scale)
    if softcap > 0.0:
        scores = softcap * torch.tanh(scores / softcap)
    cm = scores.max(dim=-1, keepdim=True).values
    scores.sub_(cm).exp_()
    lc = scores.sum(dim=-1, keepdim=True)
    oc = torch.matmul(scores.to(v_c.dtype), v_c).float()

    cm = cm.view(Hk, rep, qt, 1)
    lc = lc.view(Hk, rep, qt, 1)
    oc = oc.view(Hk, rep, qt, D)
    nm = torch.maximum(m_acc, cm)
    a0 = torch.where(torch.isfinite(m_acc), torch.exp(m_acc - nm), torch.zeros_like(m_acc))
    a1 = torch.exp(cm - nm)
    o_acc.mul_(a0).add_(oc.mul_(a1))
    l_acc.mul_(a0).add_(lc.mul_(a1))
    m_acc.copy_(nm)


def _update_gqa_lse_masked(
    q_fold: torch.Tensor,          # (Hk, rep, qt, D) bf16/fp16
    k_c: torch.Tensor,             # (Hk, kt, D) bf16/fp16
    v_c: torch.Tensor,             # (Hk, kt, D) bf16/fp16
    q_pos: torch.Tensor,           # (qt,) int32
    k_pos: torch.Tensor,           # (kt,) int32
    scale: float,
    sliding_window: int | None,
    softcap: float,
    mm_ranges: list[tuple[int, int]] | None,
    o_acc: torch.Tensor,           # (Hk, rep, qt, D) fp32
    m_acc: torch.Tensor,           # (Hk, rep, qt, 1) fp32
    l_acc: torch.Tensor,           # (Hk, rep, qt, 1) fp32
) -> None:
    """GQA-folded XMX tile with exact causal + sliding-window + mm_prefix + softcap masking."""
    Hk, rep, qt, D = q_fold.shape
    kt = k_c.shape[1]
    qg = q_fold.reshape(Hk, rep * qt, D)
    scores = torch.matmul(qg, k_c.transpose(-1, -2)).float().mul_(scale)
    if softcap > 0.0:
        scores = softcap * torch.tanh(scores / softcap)
    scores = scores.view(Hk, rep, qt, kt)

    visible = _prefill_visibility(q_pos, k_pos, sliding_window, mm_ranges)

    vis4 = visible.view(1, 1, qt, kt)
    scores.masked_fill_(~vis4, float("-inf"))
    cm = scores.max(dim=-1, keepdim=True).values
    nm = torch.maximum(m_acc, cm)
    has_valid = torch.isfinite(nm)
    safe_nm = torch.where(has_valid, nm, torch.zeros_like(nm))
    a0 = torch.where(torch.isfinite(m_acc), torch.exp(m_acc - safe_nm), torch.zeros_like(m_acc))
    p = torch.where(vis4, torch.exp(scores - safe_nm), torch.zeros_like(scores))
    oc = torch.matmul(p.view(Hk, rep * qt, kt).to(v_c.dtype), v_c).float().view(Hk, rep, qt, D)
    o_acc.mul_(a0).add_(oc)
    l_acc.mul_(a0).add_(p.sum(dim=-1, keepdim=True))
    m_acc.copy_(nm)


def _prefill_visibility(
    q_pos: torch.Tensor,
    k_pos: torch.Tensor,
    sliding_window: int | None,
    mm_ranges: list[tuple[int, int]] | None,
) -> torch.Tensor:
    """(qt, kt) mask: causal, plus bidirectional pairs inside one multimodal range, inside the window.

    vLLM's ``mm_req_doc_ranges`` are inclusive ``(start, end)`` pairs (``gpu_model_runner`` builds
    ``(offset, offset + length - 1)``; the Triton kernel tests ``<= end``).  A range with
    ``start >= end`` adds no pair beyond the causal diagonal, so it needs no special case.
    The window bounds every pair, matching vLLM's Gemma-4 rule
    (``mm_prefix_clamp_sliding_window``).  For models without that rule vLLM drops ranges wider
    than the window before they reach a backend, so both rules give the same mask here.
    """
    dist = q_pos[:, None] - k_pos[None, :]
    visible = dist >= 0
    if mm_ranges:
        for lo, hi in mm_ranges:
            in_q = (q_pos >= lo) & (q_pos <= hi)
            in_k = (k_pos >= lo) & (k_pos <= hi)
            visible = visible | (in_q[:, None] & in_k[None, :])
    if sliding_window is not None:
        visible = visible & (dist < sliding_window)
    return visible


@dataclass
class Xe2TurboQuantMetadata(TurboQuantMetadata):
    mm_prefix_range: dict[int, list[tuple[int, int]]] | None = None


class Xe2TurboQuantMetadataBuilder(TurboQuantMetadataBuilder):
    """Metadata builder with bounded workspace (no max_model_len OOM at 256K-512K)."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH

    def _reserve_workspace(self) -> None:
        if not is_workspace_manager_initialized():
            return
        scheduler_config = self.vllm_config.scheduler_config
        model_config = self.vllm_config.model_config
        parallel_config = self.vllm_config.parallel_config

        max_num_reqs = scheduler_config.max_num_seqs
        num_heads = model_config.get_num_attention_heads(parallel_config)
        num_kv_heads = self.kv_cache_spec.num_kv_heads
        head_size = self.kv_cache_spec.head_size
        max_num_splits = (
            self.vllm_config.attention_config.tq_max_kv_splits_for_cuda_graph
        )
        current_workspace_manager().get_simultaneous(
            ((max_num_reqs, num_heads, max_num_splits, head_size + 1), torch.float32),
            ((max_num_reqs, num_heads, head_size), model_config.dtype),
            ((max_num_reqs, num_heads), torch.float32),
        )
        # Bounded chunk buffer: at most CHUNK_KV + block_size tokens (<= 32 MiB),
        # independent of max_model_len (256K, 512K, etc.).
        chunk_cap = round_up(
            _chunk_kv_for_head_dim(head_size) + self.kv_cache_spec.block_size,
            self.kv_cache_spec.block_size,
        )
        cache_buf_shape = (1, num_kv_heads, chunk_cap, head_size)
        current_workspace_manager().get_simultaneous(
            (cache_buf_shape, torch.float16),
            (cache_buf_shape, torch.float16),
        )

    def build(self, common_prefix_len, common_attn_metadata: CommonAttentionMetadata, fast_build=False):
        cam = common_attn_metadata
        if self.reorder_batch_threshold is None:
            raise RuntimeError("Xe2 TurboQuant metadata builder needs reorder_batch_threshold")
        num_decodes, num_prefills, num_decode_tokens, _ = split_decodes_and_prefills(
            cam, decode_threshold=self.reorder_batch_threshold
        )
        mm_ranges = getattr(cam, "mm_req_doc_ranges", None)
        return Xe2TurboQuantMetadata(
            seq_lens=cam.seq_lens,
            slot_mapping=cam.slot_mapping,
            block_table=cam.block_table_tensor,
            query_start_loc=cam.query_start_loc,
            num_actual_tokens=cam.num_actual_tokens,
            max_query_len=cam.max_query_len,
            max_seq_len=cam.max_seq_len,
            is_prefill=(cam.max_query_len > 1),
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            query_start_loc_cpu=cam.query_start_loc_cpu,
            seq_lens_cpu=cam.seq_lens_cpu_upper_bound,
            mm_prefix_range=mm_ranges,
        )


class Xe2TurboQuantAttentionImpl(TurboQuantAttentionImpl):
    """Xe2 TurboQuant attention with SWA, D=512, mm_prefix, softcap, and bounded Chunked-LSE."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | tuple[int, int] | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        **kwargs,
    ):
        super().__init__(
            num_heads=num_heads,
            head_size=head_size,
            scale=scale,
            num_kv_heads=num_kv_heads,
            alibi_slopes=alibi_slopes,
            sliding_window=None,  # handled explicitly below
            kv_cache_dtype=kv_cache_dtype,
            logits_soft_cap=logits_soft_cap,
            attn_type=attn_type,
            kv_sharing_target_layer_name=kv_sharing_target_layer_name,
            **kwargs,
        )
        if self.sinks is not None:
            raise NotImplementedError(
                "hf_int4_g16: Xe2TurboQuantAttentionBackend does not implement attention sinks; "
                "set HF_INT4_G16_XE2_TQ_ATTN=0 to use vLLM's TurboQuant backend for this model"
            )
        self.sliding_window: int | None = _normalize_sliding_window(sliding_window)
        self.logits_soft_cap: float = float(logits_soft_cap or 0.0)
        self._chunk_kv: int = _chunk_kv_for_head_dim(self.head_size)
        self._rotate_v: bool = (
            os.environ.get("HF_INT4_G16_XE2_ROTATE_V", "1") != "0"
            and (self.head_size & (self.head_size - 1)) == 0
        )
        self._xmx_tq_decode: bool = os.environ.get("HF_INT4_G16_XMX_TQ_DECODE", "1") != "0"

    def _can_xmx_tq_decode(self, query: torch.Tensor, kv_cache: torch.Tensor) -> bool:
        if not self._xmx_tq_decode:
            return False
        if not (query.is_xpu and kv_cache.is_xpu):
            return False
        if query.dtype not in (torch.bfloat16, torch.float16):
            return False
        if self.head_size not in (128, 256, 512):
            return False
        if not (1 <= self.num_kv_groups <= 16):
            return False
        if self.tq_config.effective_value_quant_bits != 4:
            return False
        # vLLM 0.31.0 TurboQuantConfig has no QJL stage, so 4-bit MSE keys are the whole non-FP8 key format.
        if not (self.tq_config.key_fp8 or self.tq_config.key_mse_bits == 4):
            return False
        if kv_cache.dtype != torch.uint8 or kv_cache.stride(3) != 1:
            return False
        align = 4 if self.tq_config.key_fp8 else 2
        if kv_cache.data_ptr() % align != 0:
            return False
        if any(kv_cache.stride(i) % align != 0 for i in (0, 1, 2)):
            return False
        return True

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Store compressed K/V into the combined TQ cache, rotating V when enabled."""
        N = slot_mapping.shape[0]
        if N <= 0:
            return
        device = key.device
        self._ensure_on_device(layer, device)
        k = key[:N].view(N, self.num_kv_heads, self.head_size)
        v = value[:N].view(N, self.num_kv_heads, self.head_size)
        if self._rotate_v:
            # Gaussianize V channels via symmetric orthonormal Hadamard Pi before
            # uniform 4-bit/3-bit quantization (zero extra KV memory!).
            v = torch.matmul(v.float(), layer._tq_Pi).to(v.dtype)
        # (B, H, N, C) -> (B, N, H, C) for TQ kernels
        kv_cache = kv_cache.transpose(1, 2)
        self._store_kv(k, v, kv_cache, slot_mapping, layer)

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: "TurboQuantMetadata",
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            attn_metadata is not None
            and attn_metadata.is_prefill
            and attn_metadata.num_decodes > 0
            and getattr(attn_metadata, "mm_prefix_range", None)
        ):
            # Shift mm_prefix_range request indices for the prefill sub-batch.
            nd = attn_metadata.num_decodes
            self._mixed_mm_prefix_range = {
                req_idx - nd: ranges
                for req_idx, ranges in attn_metadata.mm_prefix_range.items()
                if req_idx >= nd
            }
        else:
            self._mixed_mm_prefix_range = None
        try:
            return super().forward(
                layer, query, key, value, kv_cache, attn_metadata,
                output=output, output_scale=output_scale,
                output_block_scale=output_block_scale,
            )
        finally:
            self._mixed_mm_prefix_range = None

    def _decode_attention(
        self,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TurboQuantMetadata,
        Pi: torch.Tensor,
        centroids: torch.Tensor,
        PiT: torch.Tensor | None = None,
        layer: Any = None,
    ) -> torch.Tensor:
        if self._can_xmx_tq_decode(query, kv_cache):
            key_fp8 = self.tq_config.key_fp8
            if key_fp8:
                q_in = query.contiguous()
                cent_in = None
            else:
                proj = PiT if PiT is not None else Pi.T
                q_in = (query.float() @ proj).contiguous()
                cent_in = centroids.contiguous()
            win = int(self.sliding_window) if self.sliding_window else 0
            if win > 0 and win <= 2048:
                num_splits = min(self.max_num_kv_splits, 16)
            elif self.head_size == 512:
                num_splits = max(self.max_num_kv_splits, 64)
            else:
                num_splits = self.max_num_kv_splits
            num_splits = max(1, min(int(num_splits), 256))
            out = native_l0.tq_decode_xmx_native(
                query=q_in,
                kv_cache=kv_cache,
                block_table=attn_metadata.block_table.contiguous(),
                seq_lens=attn_metadata.seq_lens.contiguous(),
                centroids=cent_in,
                attn_scale=self.scale,
                num_splits=num_splits,
                sliding_window=win,
                softcap=self.logits_soft_cap,
                key_fp8=key_fp8,
                norm_correction=self.tq_config.norm_correction,
                out_dtype=query.dtype,
            )
        elif self.sliding_window is None and self.logits_soft_cap == 0.0:
            out = super()._decode_attention(
                query, kv_cache, attn_metadata, Pi, centroids, PiT, layer
            )
        else:
            out = xe2_turboquant_decode_attention(
                query=query,
                kv_cache=kv_cache,
                block_table=attn_metadata.block_table,
                seq_lens=attn_metadata.seq_lens,
                Pi=Pi,
                centroids=centroids,
                scale=self.scale,
                mse_bits=self.tq_config.key_mse_bits,
                key_packed_size=self.tq_config.key_packed_size,
                value_quant_bits=self.tq_config.effective_value_quant_bits,
                key_fp8=self.tq_config.key_fp8,
                norm_correction=self.tq_config.norm_correction,
                PiT=PiT,
                max_num_kv_splits=self.max_num_kv_splits,
                sliding_window=self.sliding_window,
                logits_soft_cap=self.logits_soft_cap,
            )
        if self._rotate_v:
            # Since Hadamard Pi is symmetric orthonormal (H = H^T, H^2 = I) and
            # attention is linear in V, (P @ (V @ H)) @ H == P @ V with 1 tiny matmul.
            out = torch.matmul(out.float(), Pi).to(out.dtype)
        return out

    def _get_dequant_scratch(
        self, device: torch.device, Hk: int, n_deq: int, D: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if is_workspace_manager_initialized():
            k_buf, v_buf = current_workspace_manager().get_simultaneous(
                ((1, Hk, n_deq, D), torch.float16),
                ((1, Hk, n_deq, D), torch.float16),
            )
            return k_buf, v_buf
        bufs = getattr(self, "_deq_scratch", None)
        if bufs is None or bufs[0].device != device or bufs[0].shape[2] < n_deq or bufs[0].shape[1] != Hk:
            cap = max(n_deq, self._chunk_kv + 64)
            k_buf = torch.empty((1, Hk, cap, D), dtype=torch.float16, device=device)
            v_buf = torch.empty((1, Hk, cap, D), dtype=torch.float16, device=device)
            self._deq_scratch = (k_buf, v_buf)
            bufs = self._deq_scratch
        return bufs[0][:, :, :n_deq, :], bufs[1][:, :, :n_deq, :]

    def _get_native_dequant_scratch(
        self, device: torch.device, Hk: int, n_deq: int, D: int, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if is_workspace_manager_initialized():
            k_out, v_out = current_workspace_manager().get_simultaneous(
                ((Hk, n_deq, D), dtype),
                ((Hk, n_deq, D), dtype),
            )
            return k_out, v_out
        need = Hk * n_deq * D
        bufs = getattr(self, "_native_deq_scratch", None)
        if bufs is None or bufs[0].device != device or bufs[0].dtype != dtype or bufs[0].numel() < need:
            cap = max(n_deq, self._chunk_kv + 64)
            k_flat = torch.empty((Hk * cap * D,), dtype=dtype, device=device)
            v_flat = torch.empty((Hk * cap * D,), dtype=dtype, device=device)
            self._native_deq_scratch = (k_flat, v_flat)
            bufs = self._native_deq_scratch
        return bufs[0][:need].view(Hk, n_deq, D), bufs[1][:need].view(Hk, n_deq, D)

    def _dequant_kv_slice(
        self,
        kv_cache: torch.Tensor,
        block_table_row: torch.Tensor,
        c_start: int,
        c_end: int,
        centroids: torch.Tensor,
        Pi_half: torch.Tensor,
        out_dtype: torch.dtype,
        unrotate_v: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantize ONLY tokens [c_start, c_end) into reusable scratch -> (Hk, len, D)."""
        block_size = kv_cache.shape[1]
        Hk = kv_cache.shape[2]
        D = self.head_size
        blk0 = c_start // block_size
        c_aligned = blk0 * block_size
        n_deq = c_end - c_aligned
        drop = c_start - c_aligned

        use_native_deq = (
            os.environ.get("HF_INT4_G16_XE2_FAST_PREFILL", "1") != "0"
            and kv_cache.is_xpu
            and out_dtype in (torch.bfloat16, torch.float16)
            and self.tq_config.effective_value_quant_bits == 4
            and (self.tq_config.key_fp8 or self.tq_config.key_mse_bits == 4)
            and D % 32 == 0
            and kv_cache.stride(3) == 1
            and kv_cache.data_ptr() % 2 == 0
            and all(kv_cache.stride(i) % 2 == 0 for i in (0, 1, 2))
        )
        if use_native_deq:
            k_out, v_out = self._get_native_dequant_scratch(kv_cache.device, Hk, n_deq, D, out_dtype)
            native_l0.tq_dequant_native(
                kv_cache,
                block_table_row[0].contiguous(),
                None if self.tq_config.key_fp8 else centroids.contiguous(),
                k_out,
                v_out,
                n_deq,
                blk0,
                self.tq_config.key_fp8,
                self.tq_config.norm_correction,
            )
            k_s = k_out[:, drop:, :]
            v_s = v_out[:, drop:, :]
            if not self.tq_config.key_fp8 or (unrotate_v and self._rotate_v):
                Pi_out = Pi_half if Pi_half.dtype == out_dtype else Pi_half.to(out_dtype)
                if not self.tq_config.key_fp8:
                    k_s = torch.matmul(k_s, Pi_out)
                if unrotate_v and self._rotate_v:
                    v_s = torch.matmul(v_s, Pi_out)
            return k_s, v_s

        bt_slice = block_table_row[:, blk0:]
        k_buf, v_buf = self._get_dequant_scratch(kv_cache.device, Hk, n_deq, D)
        _tq_full_dequant_kv[(n_deq, Hk)](
            kv_cache,
            bt_slice,
            centroids,
            k_buf,
            v_buf,
            k_buf.stride(0),
            k_buf.stride(1),
            k_buf.stride(2),
            v_buf.stride(0),
            v_buf.stride(1),
            v_buf.stride(2),
            kv_cache.stride(0),
            kv_cache.stride(1),
            kv_cache.stride(2),
            bt_slice.stride(0),
            HEAD_DIM=D,
            BLOCK_SIZE=block_size,
            NUM_KV_HEADS=Hk,
            MSE_BYTES=self._mse_bytes,
            KPS=self.tq_config.key_packed_size,
            VQB=self.tq_config.effective_value_quant_bits,
            VAL_DATA_BYTES=self._val_data_bytes,
            MSE_BITS=self.tq_config.key_mse_bits,
            KEY_FP8=1 if self.tq_config.key_fp8 else 0,
            BLOCK_D=triton.next_power_of_2(D),
            NORM_CORRECTION=1 if self.tq_config.norm_correction else 0,
            FP8_E4B15=_use_fp8_e4b15(kv_cache.device.index or 0),
        )
        k_s = k_buf[0, :, drop:, :]
        v_s = v_buf[0, :, drop:, :]
        if not self.tq_config.key_fp8:
            k_s = torch.matmul(k_s, Pi_half)
        if unrotate_v and self._rotate_v:
            v_s = torch.matmul(v_s, Pi_half)
        return k_s.to(out_dtype), v_s.to(out_dtype)

    def _prefill_fa2_chunked_lse(
        self,
        q_seq: torch.Tensor,          # (q_len, Hq, D)
        k_cur: torch.Tensor,          # (q_len, Hk, D)
        v_cur: torch.Tensor,          # (q_len, Hk, D)
        kv_cache: torch.Tensor,
        bt_row: torch.Tensor,         # (1, max_blocks)
        past: int,
        centroids: torch.Tensor,
        Pi_half: torch.Tensor,
    ) -> torch.Tensor:
        """Ultra-fast FA2-LSE bounded-chunk continuation prefill for D<=256 full-attention."""
        q_len, Hq, D = q_seq.shape
        device = q_seq.device
        if not hasattr(self, "_cu2_q") or self._cu2_q.device != device:
            self._cu2_q = torch.zeros(2, dtype=torch.int32, device=device)
            self._cu2_k = torch.zeros(2, dtype=torch.int32, device=device)
        self._cu2_q[1] = q_len

        o_acc: torch.Tensor | None = None
        lse_acc: torch.Tensor | None = None

        def merge(o_c: torch.Tensor, lse_c: torch.Tensor):
            nonlocal o_acc, lse_acc
            lc = lse_c.transpose(0, 1).unsqueeze(-1).float()  # (q_len, Hq, 1)
            if o_acc is None:
                o_acc = o_c.float()
                lse_acc = lc
            else:
                m = torch.maximum(lse_acc, lc)
                w0 = torch.exp(lse_acc - m)
                w1 = torch.exp(lc - m)
                inv = 1.0 / (w0 + w1)
                o_acc = (o_acc * w0 + o_c.float() * w1) * inv
                lse_acc = m + torch.log(w0 + w1)

        rot_in_space = self._rotate_v and past > 0
        Pi_cur = Pi_half.to(q_seq.dtype) if rot_in_space else None
        for c_start in range(0, past, self._chunk_kv):
            c_end = min(c_start + self._chunk_kv, past)
            k_c, v_c = self._dequant_kv_slice(
                kv_cache, bt_row, c_start, c_end, centroids, Pi_half, q_seq.dtype,
                unrotate_v=not rot_in_space,
            )
            clen = c_end - c_start
            self._cu2_k[1] = clen
            o_c, lse_c = flash_attn_varlen_func(
                q=q_seq,
                k=k_c.transpose(0, 1).contiguous(),
                v=v_c.transpose(0, 1).contiguous(),
                cu_seqlens_q=self._cu2_q,
                cu_seqlens_k=self._cu2_k,
                max_seqlen_q=q_len,
                max_seqlen_k=clen,
                softmax_scale=self.scale,
                causal=False,
                return_softmax_lse=True,
                fa_version=2,
            )
            merge(o_c, lse_c)

        # Current chunk causal
        self._cu2_k[1] = q_len
        v_cur_use = torch.matmul(v_cur, Pi_cur) if rot_in_space else v_cur
        o_cur, lse_cur = flash_attn_varlen_func(
            q=q_seq,
            k=k_cur,
            v=v_cur_use,
            cu_seqlens_q=self._cu2_q,
            cu_seqlens_k=self._cu2_k,
            max_seqlen_q=q_len,
            max_seqlen_k=q_len,
            softmax_scale=self.scale,
            causal=True,
            return_softmax_lse=True,
            fa_version=2,
        )
        merge(o_cur, lse_cur)
        if rot_in_space:
            return torch.matmul(o_acc, Pi_half.float()).to(q_seq.dtype)
        return o_acc.to(q_seq.dtype)

    def _prefill_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TurboQuantMetadata,
        Pi: torch.Tensor,
        centroids: torch.Tensor,
        PiT: torch.Tensor | None = None,
        layer: Any = None,
    ) -> torch.Tensor:
        N, Hq, D = query.shape
        Hk = key.shape[1]
        mm_map = getattr(attn_metadata, "mm_prefix_range", None) or getattr(self, "_mixed_mm_prefix_range", None)
        can_fa2 = (
            _HAS_FLASH_ATTN
            and D <= 256
            and self.sliding_window is None
            and self.logits_soft_cap == 0.0
            and not mm_map
        )

        qsl = (
            attn_metadata.query_start_loc_cpu.tolist()
            if attn_metadata.query_start_loc_cpu is not None
            else attn_metadata.query_start_loc.tolist()
        )
        seq_lens_list = (
            attn_metadata.seq_lens_cpu.tolist()
            if attn_metadata.seq_lens_cpu is not None
            else attn_metadata.seq_lens.tolist()
        )
        num_reqs = len(qsl) - 1
        # Fast batch FlashAttention path for first-chunk causal full-attention with D <= 256:
        # only when every request's whole sequence is in this step (no cached prefix anywhere).
        if can_fa2 and all(int(qsl[i + 1]) - int(qsl[i]) == int(seq_lens_list[i]) for i in range(num_reqs)):
            return self._flash_attn_varlen(
                q=query,
                k=key,
                v=value,
                cu_seqlens_q=attn_metadata.query_start_loc,
                cu_seqlens_k=attn_metadata.query_start_loc,
                max_seqlen_q=attn_metadata.max_query_len,
                max_seqlen_k=attn_metadata.max_query_len,
            )

        output = torch.zeros((N, Hq, D), device=query.device, dtype=query.dtype)
        Pi_half = getattr(layer, "_tq_Pi_half", Pi.to(torch.float16))
        rep = Hq // Hk

        for i in range(num_reqs):
            q_start = int(qsl[i])
            q_end = int(qsl[i + 1])
            q_len = q_end - q_start
            if q_len <= 0:
                continue
            seq_len = int(seq_lens_list[i])
            past = seq_len - q_len
            req_mm = mm_map.get(i) if mm_map else None

            # Ultra-fast FA2-LSE bounded-chunk path for full-attention D <= 256 (Qwen3.8, Nanbeige4.3)
            if can_fa2 and not req_mm:
                output[q_start:q_end] = self._prefill_fa2_chunked_lse(
                    query[q_start:q_end].contiguous(),
                    key[q_start:q_end].contiguous(),
                    value[q_start:q_end].contiguous(),
                    kv_cache,
                    attn_metadata.block_table[i : i + 1],
                    past,
                    centroids,
                    Pi_half,
                )
                continue

            # GQA-folded XMX tiled online-LSE path (D=512, SWA, mm_prefix, softcap)
            q_tile_sz = int(os.environ.get("HF_INT4_G16_XE2_Q_TILE", str(_Q_TILE)))
            q_fold = query[q_start:q_end].transpose(0, 1).contiguous().view(Hk, rep, q_len, D)
            k_cur = key[q_start:q_end].transpose(0, 1).contiguous()   # (Hk, q_len, D)
            v_cur = value[q_start:q_end].transpose(0, 1).contiguous() # (Hk, q_len, D)
            rot_in_space = self._rotate_v and past > 0
            if rot_in_space:
                # Rotate only the small current chunk V once; keep prefix V in rotated space
                # and unrotate final output once (saves O(past) Hadamard matmuls!).
                v_cur = torch.matmul(v_cur.float(), Pi).to(v_cur.dtype)

            # Pre-slice contiguous per-Q-tile views/accumulators (zero copies inside KV loop!).
            q_ranges = [(qt0, min(qt0 + q_tile_sz, q_len)) for qt0 in range(0, q_len, q_tile_sz)]
            q_tiles = [q_fold[:, :, qt0:qt1, :].contiguous() for qt0, qt1 in q_ranges]
            o_tiles = [torch.zeros((Hk, rep, qt1 - qt0, D), device=query.device, dtype=torch.float32) for qt0, qt1 in q_ranges]
            m_tiles = [torch.full((Hk, rep, qt1 - qt0, 1), float("-inf"), device=query.device, dtype=torch.float32) for qt0, qt1 in q_ranges]
            l_tiles = [torch.zeros((Hk, rep, qt1 - qt0, 1), device=query.device, dtype=torch.float32) for qt0, qt1 in q_ranges]

            fast_pf = (
                query.is_xpu
                and query.dtype in (torch.bfloat16, torch.float16)
                and os.environ.get("HF_INT4_G16_XE2_FAST_PREFILL", "1") != "0"
            )
            max_qt = max(qt1 - qt0 for qt0, qt1 in q_ranges)
            max_kt = min(max(past, q_len), self._chunk_kv)
            scores_buf = (
                torch.empty((Hk * rep * max_qt * max_kt,), device=query.device, dtype=query.dtype)
                if fast_pf and max_kt > 0 else None
            )
            oc_buf = (
                torch.empty((Hk * rep * max_qt * D,), device=query.device, dtype=query.dtype)
                if fast_pf else None
            )

            # 1) Cached prefix [kv_lo, past) in bounded chunks (never reads evicted SWA blocks).
            if past > 0:
                kv_lo = max(0, past - (self.sliding_window - 1)) if self.sliding_window else 0
                bt_row = attn_metadata.block_table[i : i + 1]
                for c_start in range(kv_lo, past, self._chunk_kv):
                    c_end = min(c_start + self._chunk_kv, past)
                    k_c, v_c = self._dequant_kv_slice(
                        kv_cache, bt_row, c_start, c_end, centroids, Pi_half, query.dtype,
                        unrotate_v=not rot_in_space,
                    )
                    # Unmasked fast path when every query tile in range sees every key in [c_start, c_end).
                    prefix_all_visible = (self.sliding_window is None) and (not req_mm)
                    k_pos = None if prefix_all_visible else torch.arange(c_start, c_end, device=query.device, dtype=torch.int32)
                    for ti, (qt0, qt1) in enumerate(q_ranges):
                        if self.sliding_window is not None and (past + qt0) - (c_end - 1) >= self.sliding_window:
                            continue
                        if prefix_all_visible or (
                            self.sliding_window is not None
                            and not req_mm
                            and (past + qt1 - 1) - c_start < self.sliding_window
                        ):
                            _update_gqa_lse_unmasked(
                                q_tiles[ti],
                                k_c,
                                v_c,
                                self.scale,
                                self.logits_soft_cap,
                                o_tiles[ti],
                                m_tiles[ti],
                                l_tiles[ti],
                                scores_buf=scores_buf,
                                oc_buf=oc_buf,
                            )
                        else:
                            q_pos = torch.arange(past + qt0, past + qt1, device=query.device, dtype=torch.int32)
                            _update_gqa_lse_masked(
                                q_tiles[ti],
                                k_c,
                                v_c,
                                q_pos,
                                k_pos,
                                self.scale,
                                self.sliding_window,
                                self.logits_soft_cap,
                                req_mm,
                                o_tiles[ti],
                                m_tiles[ti],
                                l_tiles[ti],
                            )

            # 2) Current chunk [past, seq_len) directly from raw K/V (zero dequant).
            pure_causal_fast = fast_pf and (self.sliding_window is None) and (not req_mm)
            for c0 in range(0, q_len, self._chunk_kv):
                c1 = min(c0 + self._chunk_kv, q_len)
                k_sub = k_cur[:, c0:c1, :].contiguous()
                v_sub = v_cur[:, c0:c1, :].contiguous()
                k_pos = None if pure_causal_fast else torch.arange(past + c0, past + c1, device=query.device, dtype=torch.int32)
                for ti, (qt0, qt1) in enumerate(q_ranges):
                    if not req_mm and qt1 - 1 < c0:
                        continue
                    if self.sliding_window is not None and (qt0 - (c1 - 1)) >= self.sliding_window:
                        continue
                    if pure_causal_fast:
                        # Strictly below diagonal -> unmasked; straddling diagonal -> fused causal mask.
                        all_vis = (c1 - 1) <= qt0
                        _update_gqa_lse_unmasked(
                            q_tiles[ti],
                            k_sub,
                            v_sub,
                            self.scale,
                            self.logits_soft_cap,
                            o_tiles[ti],
                            m_tiles[ti],
                            l_tiles[ti],
                            scores_buf=scores_buf,
                            oc_buf=oc_buf,
                            causal_qt=0 if all_vis else (qt1 - qt0),
                            causal_base=0 if all_vis else (qt0 - c0),
                        )
                    else:
                        q_pos = torch.arange(past + qt0, past + qt1, device=query.device, dtype=torch.int32)
                        _update_gqa_lse_masked(
                            q_tiles[ti],
                            k_sub,
                            v_sub,
                            q_pos,
                            k_pos,
                            self.scale,
                            self.sliding_window,
                            self.logits_soft_cap,
                            req_mm,
                            o_tiles[ti],
                            m_tiles[ti],
                            l_tiles[ti],
                        )

            o_cat = torch.cat([o_tiles[ti] / l_tiles[ti].clamp_min(1e-20) for ti in range(len(q_ranges))], dim=2)
            out_req = o_cat.view(Hq, q_len, D).transpose(0, 1)
            if rot_in_space:
                out_req = torch.matmul(out_req, Pi)
            output[q_start:q_end] = out_req.to(query.dtype)

        return output


class Xe2TurboQuantAttentionBackend(TurboQuantAttentionBackend):
    """Out-of-tree Xe2 TurboQuant backend supporting SWA, mm_prefix, D=512, and 512K+."""

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        return True

    @staticmethod
    def get_impl_cls() -> type["Xe2TurboQuantAttentionImpl"]:
        return Xe2TurboQuantAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["Xe2TurboQuantMetadataBuilder"]:
        return Xe2TurboQuantMetadataBuilder


def register_xe2_attention_backend() -> bool:
    """Register ``Xe2TurboQuantAttentionBackend`` for ``TURBOQUANT`` on XPU."""
    if os.environ.get("HF_INT4_G16_XE2_TQ_ATTN", "1") == "0":
        return False
    try:
        from vllm.v1.attention.backends.registry import (
            AttentionBackendEnum,
            register_backend,
        )
    except ImportError as e:
        logger.warning("hf_int4_g16: Xe2TurboQuantAttentionBackend not registered (%s); "
                       "TurboQuant KV runs on stock vLLM", e)
        return False
    register_backend(
        AttentionBackendEnum.TURBOQUANT,
        "hf_int4_g16_xpu.attn_xe2.Xe2TurboQuantAttentionBackend",
    )
    logger.info_once(
        "hf_int4_g16: registered Xe2TurboQuantAttentionBackend (SWA, mm_prefix, D=512, bounded Chunked-LSE)"
    )
    return True
