"""CPU unit tests for native output-column padding (Issue #17: Qwen3.8-27B TP=4 N=24 & Granite N=1064)."""
from __future__ import annotations

import pytest
import torch

from hf_int4_g16_xpu.format import (
    HAD_SEED,
    check_payload,
    native_padded_n,
    pad_packed_output_columns,
    quantize_pack_hf_int4,
    rotate_had_noperm,
    signs_for_k,
    unpack_hf_int4_reference,
)


@pytest.mark.parametrize("n,want", [
    (1, 32),
    (8, 32),
    (16, 32),
    (24, 32),     # Qwen3.8-27B gdn.in_proj_ba at TP=4
    (32, 32),
    (48, 48),     # Qwen3.8-27B gdn.in_proj_ba at TP=2
    (96, 96),     # Qwen3.8-27B gdn.in_proj_ba at TP=1
    (1064, 1072), # GraniteMoeHybrid Mamba in_proj
    (1072, 1072),
])
def test_native_padded_n(n, want):
    assert native_padded_n(n) == want
    assert want >= 32 and want % 16 == 0


def test_native_padded_n_rejects_non_positive():
    with pytest.raises(ValueError, match="positive"):
        native_padded_n(0)


@pytest.mark.parametrize("n,k", [
    (24, 5120),   # Exact Qwen3.8-27B gdn.in_proj_ba TP=4 shard
    (16, 256),    # Narrow N < 32 (fails DPAS without padding)
    (1064, 256),  # Exact GraniteMoeHybrid Mamba in_proj
])
def test_pad_packed_output_columns_exact_zero_and_bit_identical(n, k):
    g = torch.Generator().manual_seed(1700 + n)
    w = (torch.randn(n, k, generator=g) * 0.2).bfloat16()
    packed = quantize_pack_hf_int4(w, seed=HAD_SEED, device="cpu")
    bc = torch.randn(n, generator=g, dtype=torch.float32) * 0.05

    q_pad, u_pad, d_pad, bc_pad, n_unpadded = pad_packed_output_columns(
        packed["q_pack"], packed["u_pack"], packed["d_row"], bc,
    )
    n_pad = native_padded_n(n)
    assert n_unpadded == n
    assert q_pad.shape == (k // 8, n_pad) and q_pad.is_contiguous()
    assert u_pad.shape == (k // 64, n_pad) and u_pad.is_contiguous()
    assert d_pad.shape == (n_pad,) and d_pad.is_contiguous()
    assert bc_pad is not None and bc_pad.shape == (n_pad,) and bc_pad.is_contiguous()

    # Scales remain finite and positive on padded columns; dummy weights decode to exact zero.
    check_payload("d_row", d_pad, "padded d_row")
    check_payload("bias_corr", bc_pad, "padded bias_corr")
    codes_orig = unpack_hf_int4_reference(packed["q_pack"], packed["u_pack"])
    codes_pad = unpack_hf_int4_reference(q_pad, u_pad)
    assert torch.equal(codes_pad[:n], codes_orig)
    assert torch.equal(codes_pad[n:], torch.zeros((n_pad - n, k), dtype=torch.int8))
    assert torch.equal(bc_pad[n:], torch.zeros(n_pad - n, dtype=torch.float32))

    # Reference linear output on padded weights sliced to [:n] matches unpadded.
    x = torch.randn(4, k, generator=g).bfloat16()
    bias = torch.randn(n, generator=g).bfloat16()
    signs = signs_for_k(k, HAD_SEED, "cpu")
    xr = rotate_had_noperm(x, signs)

    bias_pad = torch.nn.functional.pad(bias, (0, n_pad - n))
    y_orig_f64 = (xr.double() @ codes_orig.double().T) * packed["d_row"].double() + bc.double() + bias.double()
    y_pad_f64 = (xr.double() @ codes_pad.double().T) * d_pad.double() + bc_pad.double() + bias_pad.double()
    assert torch.allclose(y_pad_f64[:, :n], y_orig_f64, rtol=1e-12, atol=1e-12)
    assert torch.equal(y_pad_f64[:, n:], torch.zeros((4, n_pad - n), dtype=torch.float64))

    y_orig = (xr @ codes_orig.float().T) * packed["d_row"] + bc + bias.float()
    y_pad = (xr @ codes_pad.float().T) * d_pad + bc_pad + bias_pad.float()
    # CPU SGEMM N-tiling at K=5120 can differ by a few ULPs across N=24 vs N=32.
    assert torch.allclose(y_pad[:, :n], y_orig, rtol=1e-5, atol=1e-4)
    assert torch.equal(y_pad[:, n:], torch.zeros((4, n_pad - n), dtype=torch.float32))


def test_pad_packed_output_columns_noop_when_already_aligned():
    g = torch.Generator().manual_seed(48)
    w = torch.randn(48, 256, generator=g).bfloat16()
    packed = quantize_pack_hf_int4(w, seed=HAD_SEED, device="cpu")
    q, u, d, bc, n_unpadded = pad_packed_output_columns(
        packed["q_pack"], packed["u_pack"], packed["d_row"], None,
    )
    assert n_unpadded == 0
    assert q is packed["q_pack"] and u is packed["u_pack"] and d is packed["d_row"] and bc is None
