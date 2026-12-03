"""XPU Triton correctness tests for XeBit3 (W3A16 and W3A8) (v0.7.0)."""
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

    xr = rotate_had_noperm(x_cpu.float(), signs_cpu)
    wi8 = unpack_xebit3_reference(p["q_pack"], p["u_pack"]).float()
    if mode == "w3a8":
        sx = xr.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127.0
        xi = torch.round(xr / sx).clamp(-127.0, 127.0)
        ref = (xi @ wi8.t()) * (sx * p["d_row"][None, :])
    else:
        ref = (xr @ wi8.t()) * p["d_row"][None, :]
    ref = (ref + bias_cpu.float()[None, :] + bc_cpu[None, :]).to(torch.bfloat16)

    # bf16 rounding tolerance (1-2 ULP across K up to 5120)
    torch.testing.assert_close(out_xpu.float(), ref.float(), rtol=2e-2, atol=2e-2)
