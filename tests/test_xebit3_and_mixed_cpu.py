"""CPU unit tests for XeBit3 (xebit3_g16/1) and XeBitMixed (xebit_mixed/1) (v0.7.0)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

import hf_int4_g16_xpu as pkg
from hf_int4_g16_xpu.format import (
    FORMAT_VERSION,
    FORMAT_VERSION_V2,
    FORMAT_VERSION_XEBIT3,
    FORMAT_VERSION_XEBIT_MIXED,
    HAD_BLOCK_RULE_V2,
    HAD_SEED,
    LAYOUT_XEBIT3_V1,
    LAYOUT_XEBIT_MIXED_V1,
    ROTATION_V2,
    had_block_for_k,
    pack_xebit3_words,
    pad_packed_xebit3_output_columns,
    quantize_pack_hf_int4,
    quantize_pack_xebit3,
    rotate_had_noperm,
    sign_sha256_for_k,
    signs_for_k,
    unpack_xebit3_reference,
    unpack_xebit3_words,
    xebit_mixed_tier_label,
    xebit_tier_for_version,
)
from hf_int4_g16_xpu.ops import xebit3_g16_linear
from hf_int4_g16_xpu.tensor_manifest import verify_pack_unpack


def test_xebit3_and_mixed_tier_mapping():
    assert pkg.XEBIT_TIER_3 == "XeBit3"
    assert pkg.XEBIT_TIER_MIXED == "XeBitMixed"
    assert xebit_tier_for_version(FORMAT_VERSION_XEBIT3) == "XeBit3"
    assert xebit_tier_for_version(FORMAT_VERSION_XEBIT_MIXED) == "XeBitMixed"
    assert xebit_mixed_tier_label(3.595) == "XeBit3.6m"
    assert xebit_mixed_tier_label(3.54) == "XeBit3.5m"
    with pytest.raises(ValueError, match="positive finite"):
        xebit_mixed_tier_label(0.0)


@pytest.mark.parametrize("n,k", [(17, 64), (24, 128), (48, 192), (64, 256)])
def test_xebit3_pack_unpack_bit_exact_and_manifest_check(n: int, k: int):
    torch.manual_seed(1234 + n + k)
    qp4 = torch.randint(0, 8, (n, k), dtype=torch.uint8)
    um1 = torch.randint(0, 16, (n, k // 16), dtype=torch.uint8)
    q_pack, u_pack = pack_xebit3_words(qp4, um1)

    assert q_pack.shape == (3 * (k // 32), n) and q_pack.dtype == torch.int32
    assert u_pack.shape == (k // 64, n) and u_pack.dtype == torch.int16

    qp4_rt, um1_rt = unpack_xebit3_words(q_pack, u_pack)
    assert torch.equal(qp4_rt, qp4)
    assert torch.equal(um1_rt, um1)

    wi8 = unpack_xebit3_reference(q_pack, u_pack)
    expected = ((qp4.to(torch.int16) - 4) * (um1.to(torch.int16) + 1).repeat_interleave(16, dim=1)).to(torch.int8)
    assert torch.equal(wi8, expected)
    assert int(wi8.min()) >= -64 and int(wi8.max()) <= 48

    # tensor_manifest verifier auto-detects XeBit3 via 6:1 row ratio
    verify_pack_unpack(q_pack, u_pack)


def test_xebit3_verify_pack_unpack_rejects_bad_ratio():
    q_bad = torch.zeros((7, 32), dtype=torch.int32)
    u_bad = torch.zeros((1, 32), dtype=torch.int16)
    with pytest.raises(ValueError, match="unsupported packed row ratio"):
        verify_pack_unpack(q_bad, u_bad)


def test_xebit3_pack_rejects_out_of_range_inputs():
    with pytest.raises(ValueError, match="q_plus4"):
        pack_xebit3_words(torch.full((8, 64), 8, dtype=torch.uint8), torch.zeros((8, 4), dtype=torch.uint8))
    with pytest.raises(ValueError, match="u_minus1"):
        pack_xebit3_words(torch.zeros((8, 64), dtype=torch.uint8), torch.full((8, 4), 16, dtype=torch.uint8))


@pytest.mark.parametrize("n,n_pad", [(24, 32), (32, 32), (33, 48), (1064, 1072)])
def test_xebit3_n_padding_exact_zero_columns(n: int, n_pad: int):
    torch.manual_seed(77 + n)
    w = torch.randn((n, 128), dtype=torch.float32) * 0.05
    p = quantize_pack_xebit3(w)
    bc = torch.randn((n,), dtype=torch.float32) * 0.01
    qp, up, dp, bcp, orig = pad_packed_xebit3_output_columns(p["q_pack"], p["u_pack"], p["d_row"], bc)
    assert qp.shape == (3 * (128 // 32), n_pad)
    assert up.shape == (128 // 64, n_pad)
    assert dp.shape == (n_pad,)
    assert bcp is not None and bcp.shape == (n_pad,)
    assert orig == (0 if n == n_pad else n)

    wi8_orig = unpack_xebit3_reference(p["q_pack"], p["u_pack"])
    wi8_pad = unpack_xebit3_reference(qp, up)
    assert torch.equal(wi8_pad[:n], wi8_orig)
    if n_pad > n:
        assert torch.all(wi8_pad[n:] == 0)
        assert torch.all(bcp[n:] == 0)


@pytest.mark.parametrize("k", [64, 128])
@pytest.mark.parametrize("mode", ["w3a16", "w3a8"])
def test_xebit3_cpu_linear_matches_reference(k: int, mode: str):
    torch.manual_seed(2026 + k)
    n, m = 48, 5
    w = torch.randn((n, k), dtype=torch.float32) * 0.04
    p = quantize_pack_xebit3(w)
    signs = signs_for_k(k, HAD_SEED, "cpu")
    x = torch.randn((m, k), dtype=torch.bfloat16)
    bias = torch.randn((n,), dtype=torch.bfloat16) * 0.02
    bc = torch.randn((n,), dtype=torch.float32) * 0.01

    out = xebit3_g16_linear(
        x, p["q_pack"], p["u_pack"], p["d_row"], signs,
        bias=bias, bias_corr=bc, backend="auto", mode=mode, had_block=had_block_for_k(k),
    )

    xr = rotate_had_noperm(x.float(), signs)
    wi8 = unpack_xebit3_reference(p["q_pack"], p["u_pack"]).float()
    if mode == "w3a8":
        sx = xr.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127.0
        xi = torch.round(xr / sx).clamp(-127.0, 127.0)
        ref = (xi @ wi8.t()) * (sx * p["d_row"][None, :])
    else:
        ref = (xr @ wi8.t()) * p["d_row"][None, :]
    ref = (ref + bias.float()[None, :] + bc[None, :]).to(torch.bfloat16)
    assert torch.allclose(out.float(), ref.float(), rtol=1e-4, atol=1e-4)


def test_xebit3_native_backend_fails_closed():
    p = quantize_pack_xebit3(torch.randn((32, 128), dtype=torch.float32))
    signs = signs_for_k(128, HAD_SEED, "cpu")
    with pytest.raises(RuntimeError, match="native Level-Zero XeBit3 kernels are not yet shipped"):
        xebit3_g16_linear(
            torch.randn((2, 128), dtype=torch.bfloat16),
            p["q_pack"], p["u_pack"], p["d_row"], signs,
            backend="native", mode="w3a16",
        )


def _write_mini_checkpoint(
    root: Path,
    format_version: str,
    layout: str,
    mod_bits: dict[str, int],
    k: int = 128,
    n: int = 32,
):
    tensors = {}
    qmods = {}
    for name, bits in mod_bits.items():
        w = torch.randn((n, k), dtype=torch.float32) * 0.05
        packed = quantize_pack_xebit3(w) if bits == 3 else quantize_pack_hf_int4(w)
        full = f"model.{name}"
        tensors[f"{full}.q_pack"] = packed["q_pack"]
        tensors[f"{full}.u_pack"] = packed["u_pack"]
        tensors[f"{full}.d_row"] = packed["d_row"]
        entry = {"shape": [n, k], "bias_corr": False, "had_block": had_block_for_k(k)}
        if format_version == FORMAT_VERSION_XEBIT_MIXED:
            entry["bits"] = bits
        qmods[name] = entry
    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, str(root / shard))
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {},
        "weight_map": {name: shard for name in tensors},
    }))
    (root / "quantization_config.json").write_text(json.dumps({
        "quant_method": "xebit",
        "format_version": format_version,
        "layout": layout,
        "rotation": ROTATION_V2,
        "had_block_rule": HAD_BLOCK_RULE_V2,
        "group_size": 16,
        "had_seed": HAD_SEED,
        "sign_sha256_by_k": {str(k): sign_sha256_for_k(k, HAD_SEED)},
        "quantized_modules": qmods,
    }))
    return tensors


def test_vllm_xebit3_and_mixed_admission_and_fail_closed(tmp_path: Path):
    pytest.importorskip("vllm")
    from hf_int4_g16_xpu.vllm_plugin import HFInt4G16LinearMethod, XeBit3Config, XeBitConfig

    # 1) Pure XeBit3 admission via XeBit3Config
    d3 = tmp_path / "xebit3"
    d3.mkdir()
    _write_mini_checkpoint(d3, FORMAT_VERSION_XEBIT3, LAYOUT_XEBIT3_V1, {
        "layers.0.mlp.gate_proj": 3,
        "layers.0.mlp.up_proj": 3,
        "layers.0.mlp.down_proj": 3,
    })
    cfg3 = XeBit3Config.from_config({"format_version": FORMAT_VERSION_XEBIT3})
    assert cfg3.get_name() == "xebit3" and cfg3.xebit_tier == "XeBit3"
    cfg3.maybe_update_config(str(d3))
    assert cfg3.quantized_modules["layers.0.mlp.down_proj"]["bits"] == 3

    # 2) Mixed XeBit3 + XeBit4 admission via XeBitConfig (homogeneous fused gate_up=3b, down=4b)
    dm = tmp_path / "xebit_mixed"
    dm.mkdir()
    _write_mini_checkpoint(dm, FORMAT_VERSION_XEBIT_MIXED, LAYOUT_XEBIT_MIXED_V1, {
        "layers.0.mlp.gate_proj": 3,
        "layers.0.mlp.up_proj": 3,
        "layers.0.mlp.down_proj": 4,
    })
    cfgm = XeBitConfig.from_config({"format_version": FORMAT_VERSION_XEBIT_MIXED})
    assert cfgm.xebit_tier == "XeBitMixed"
    cfgm.maybe_update_config(str(dm))
    assert cfgm.quantized_modules["layers.0.mlp.gate_proj"]["bits"] == 3
    assert cfgm.quantized_modules["layers.0.mlp.down_proj"]["bits"] == 4
    m_gate_up = HFInt4G16LinearMethod(cfgm, ["layers.0.mlp.gate_proj", "layers.0.mlp.up_proj"])
    m_down = HFInt4G16LinearMethod(cfgm, ["layers.0.mlp.down_proj"])
    assert m_gate_up.bits == 3 and m_down.bits == 4

    # 3) Fail-closed: mixed bit-widths inside one fused linear (gate=3b, up=4b) MUST raise
    dbad = tmp_path / "xebit_mixed_bad_fused"
    dbad.mkdir()
    _write_mini_checkpoint(dbad, FORMAT_VERSION_XEBIT_MIXED, LAYOUT_XEBIT_MIXED_V1, {
        "layers.0.mlp.gate_proj": 3,
        "layers.0.mlp.up_proj": 4,
    })
    cfg_bad = XeBitConfig.from_config({"format_version": FORMAT_VERSION_XEBIT_MIXED})
    cfg_bad.maybe_update_config(str(dbad))
    with pytest.raises(ValueError, match="mixed bit-widths"):
        HFInt4G16LinearMethod(cfg_bad, ["layers.0.mlp.gate_proj", "layers.0.mlp.up_proj"])

    # 4) Fail-closed: missing bits in xebit_mixed/1 MUST raise
    qc_path = dbad / "quantization_config.json"
    qc = json.loads(qc_path.read_text())
    del qc["quantized_modules"]["layers.0.mlp.gate_proj"]["bits"]
    qc_path.write_text(json.dumps(qc))
    cfg_missing = XeBitConfig.from_config({"format_version": FORMAT_VERSION_XEBIT_MIXED})
    with pytest.raises(ValueError, match="requires explicit per-module bits"):
        cfg_missing.maybe_update_config(str(dbad))
