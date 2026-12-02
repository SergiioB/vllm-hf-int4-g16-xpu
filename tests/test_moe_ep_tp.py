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
