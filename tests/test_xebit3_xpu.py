"""XPU native Level-Zero & Triton correctness tests for XeBit3 (W3A16 and W3A8) (v0.8.0)."""
from __future__ import annotations

import pytest
import torch

from hf_int4_g16_xpu.format import (
    HAD_SEED,
    had_block_for_k,
    quantize_pack_xebit3,
    rotate_had_noperm,
    signs_for_k,
    unpack_xebit3_reference,
)
from hf_int4_g16_xpu.ops import xebit3_g16_linear

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="requires Intel XPU device",
)


def _exact_ref(x_cpu, p, signs_cpu, bias_cpu, bc_cpu, mode):
    xr = rotate_had_noperm(x_cpu.float(), signs_cpu)
    wi8 = unpack_xebit3_reference(p["q_pack"], p["u_pack"]).float()
    if mode == "w3a8":
        sx = xr.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127.0
        xi = torch.round(xr / sx).clamp(-127.0, 127.0)
        ref = (xi @ wi8.t()) * (sx * p["d_row"][None, :])
    else:
        ref = (xr @ wi8.t()) * p["d_row"][None, :]
    if bias_cpu is not None:
        ref = ref + bias_cpu.float()[None, :]
    if bc_cpu is not None:
        ref = ref + bc_cpu[None, :]
    return ref.to(torch.bfloat16)


@pytest.mark.parametrize("m,n,k", [(1, 64, 128), (4, 48, 64), (19, 128, 256), (33, 64, 5120)])
@pytest.mark.parametrize("mode", ["w3a16", "w3a8"])
def test_xebit3_xpu_triton_matches_exact_reference(m: int, n: int, k: int, mode: str):
    torch.manual_seed(9000 + m + n + k)
    w = torch.randn((n, k), dtype=torch.float32) * 0.04
    p = quantize_pack_xebit3(w)
    signs_cpu = signs_for_k(k, HAD_SEED, "cpu")
    x_cpu = torch.randn((m, k), dtype=torch.bfloat16)
    bias_cpu = torch.randn((n,), dtype=torch.bfloat16) * 0.02
    bc_cpu = torch.randn((n,), dtype=torch.float32) * 0.01

    out_xpu = xebit3_g16_linear(
        x_cpu.to("xpu"),
        p["q_pack"].to("xpu"),
        p["u_pack"].to("xpu"),
        p["d_row"].to("xpu"),
        signs_cpu.to("xpu"),
        bias=bias_cpu.to("xpu"),
        bias_corr=bc_cpu.to("xpu"),
        backend="triton",
        mode=mode,
        had_block=had_block_for_k(k),
    ).cpu()
    ref = _exact_ref(x_cpu, p, signs_cpu, bias_cpu, bc_cpu, mode)
    torch.testing.assert_close(out_xpu.float(), ref.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 32, 64),       # Had64 M=1 fused decode (128-GRF)
        (1, 64, 128),      # Had128 M=1 fused decode (128-GRF)
        (1, 5120, 5120),   # Qwen3.8-27B attention/MLP M=1
        (1, 5120, 17408),  # Qwen3.8-27B down_proj K=17408 M=1
        (4, 48, 192),      # Had64 M=4 Digit-DPAS / W3A8 (m8_sk4 128-GRF)
        (8, 64, 256),      # M=8 (m16_sk4 128-GRF)
        (16, 64, 512),     # M=16 (m32_sk4 128-GRF)
        (19, 128, 256),    # M=19 (2*M=38 -> tall m64 256-GRF for W3A16, m32_sk4 for W3A8)
        (65, 64, 5120),    # M=65 (tall m128 256-GRF)
    ],
)
@pytest.mark.parametrize("mode", ["w3a16", "w3a8"])
@pytest.mark.parametrize("use_bc", [False, True])
def test_xebit3_xpu_native_l0_matches_exact_reference(m: int, n: int, k: int, mode: str, use_bc: bool):
    torch.manual_seed(14000 + m + n + k + (1 if use_bc else 0))
    w = torch.randn((n, k), dtype=torch.float32) * 0.04
    p = quantize_pack_xebit3(w)
    signs_cpu = signs_for_k(k, HAD_SEED, "cpu")
    x_cpu = torch.randn((m, k), dtype=torch.bfloat16)
    bc_cpu = (torch.randn((n,), dtype=torch.float32) * 0.01) if use_bc else None

    out_xpu = xebit3_g16_linear(
        x_cpu.to("xpu"),
        p["q_pack"].to("xpu"),
        p["u_pack"].to("xpu"),
        p["d_row"].to("xpu"),
        signs_cpu.to("xpu"),
        bias=None,
        bias_corr=bc_cpu.to("xpu") if bc_cpu is not None else None,
        backend="native",
        mode=mode,
        had_block=had_block_for_k(k),
    ).cpu()
    ref = _exact_ref(x_cpu, p, signs_cpu, None, bc_cpu, mode)
    torch.testing.assert_close(out_xpu.float(), ref.float(), rtol=2e-2, atol=2e-2)
