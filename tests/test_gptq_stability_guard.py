"""The per-projection stability guard of the Full-H GPTQ solver (``gptq_family.GroupSolver``).

Plain GPTQ can run away on an ill-conditioned Hessian (Nanbeige4.3-33B layer 19 down_proj: wSQNR -11.5 dB
against +22.1 dB for RTN).  The guard keeps the default-damped solution only when it is finite, no worse than
RTN on the exact undamped Hessian loss and not far below RTN in weight SQNR; otherwise it walks a damping
ladder and finally falls back to RTN.  Everything here is deterministic.  The solver tests run on the CPU and,
when present, on the XPU.
"""
from __future__ import annotations

import json
import math

import pytest
import torch
from safetensors import safe_open

from hf_int4_g16_xpu import gptq_family as G
from hf_int4_g16_xpu import tensor_manifest
from hf_int4_g16_xpu.converter import convert
from hf_int4_g16_xpu.format import (
    HAD_SEED,
    _q_u_from_logical,
    pack_native_words,
    quantize_pack_hf_int4,
)
from tiny_models import PROJECTIONS, make_llama, write_rtn_as_packed

DEVICES = ["cpu", pytest.param("xpu:0", marks=pytest.mark.skipif(not torch.xpu.is_available(), reason="no XPU"))]

K, N = 256, 32  # Had128-eligible width, a few rows
DEFAULT_DAMP = 0.05  # DAMP_BY_GROUP["attn_in"]
UNDER_DAMPED = 1e-9  # a group whose damping is far below the Hessian's smallest useful eigenvalue


def weights(n=N, k=K, seed=5):
    return torch.randn(n, k, generator=torch.Generator().manual_seed(seed)) * 0.0253  # the Nanbeige down_proj std


def ill_conditioned_hessian(k=K, rank=128, spread=4.0, seed=1):
    """Giant outlier channels and strong off-diagonal coupling.

    ``H = V V^T`` with ``V = A * gain``: rank-``rank`` coupling between all channels and per-channel gains that
    are log-normal with sigma ``spread``, so a few channels carry nearly all of the Hessian energy.
    """
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(k, rank, generator=g, dtype=torch.float64)
    gain = torch.exp(spread * torch.randn(k, generator=g, dtype=torch.float64))
    v = a * gain[:, None]
    return v @ v.T


def well_conditioned_hessian(k=K, tokens=4096, seed=3):
    """Second moment of correlated activations with mild outlier channels: the healthy case."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, k, generator=g) + 0.7 * (torch.randn(tokens, 4, generator=g) @ torch.randn(4, k, generator=g))
    x[:, :3] *= 8.0
    return (x.T.double() @ x.double()) / tokens


def rtn_of(w_rot, device):
    """RTN of a rotated-domain weight: ``(dequantized, packed tensors on the CPU)``."""
    q8, um1, d = _q_u_from_logical(w_rot.to(device))
    qp, up = pack_native_words(q8, um1)
    u = (um1.float() + 1.0).repeat_interleave(16, dim=1)
    return (q8.float() - 8.0) * u * d[:, None], {"q_pack": qp, "u_pack": up, "d_row": d.detach().cpu().float().contiguous()}


def unguarded(w_rot, h, damp, device):
    """What ``gptq_solve`` returned before the guard existed, plus the stats that show a runaway."""
    u, dead = G.compute_cholesky_U_cpu_fp64(h, damp)
    _, _, d = _q_u_from_logical(w_rot.to(device))
    q, q8, um1 = G.gptq_solve(w_rot.to(device), u.to(device), dead.to(device), d, bs=128)
    qp, up = pack_native_words(q8, um1)
    frac_sat = float(((q8.int() - 8).abs() >= 7).float().mean())
    return {"q": q, "q_pack": qp, "u_pack": up, "d_row": d.cpu(), "frac_sat": frac_sat,
            "sqnr": G.weight_sqnr_db(w_rot.to(device), q)}


def guarded(w_rot, h, damp, device, ladder=None):
    w = w_rot.to(device)
    q_rtn, rtn = rtn_of(w_rot, device)
    _, _, d = _q_u_from_logical(w)
    solver = G.GroupSolver(h, damp, device, log=lambda _msg: None)
    try:
        sol = solver.solve(w, d, q_rtn, rtn, label="test")
        h_dev = solver.H_dev
        return sol, q_rtn, rtn, G.hessian_loss(w, q_rtn, h_dev), G.hessian_loss(w, sol["q_rot"], h_dev)
    finally:
        solver.close()


@pytest.mark.parametrize("device", DEVICES)
def test_the_synthetic_hessian_really_makes_plain_gptq_run_away(device):
    w, h = weights(), ill_conditioned_hessian()
    raw = unguarded(w, h, UNDER_DAMPED, device)
    q_rtn, _ = rtn_of(w, device)
    h_dev = h.float().to(device)
    assert math.isfinite(raw["sqnr"]) and raw["sqnr"] < 0.0, raw["sqnr"]  # worse than a zero weight
    assert raw["frac_sat"] > 0.5, raw["frac_sat"]  # most codes pinned at |q| >= 7
    assert G.hessian_loss(w.to(device), raw["q"], h_dev) > G.hessian_loss(w.to(device), q_rtn, h_dev)  # worse than RTN


@pytest.mark.parametrize("device", DEVICES)
def test_the_guard_escalates_a_runaway_to_a_stable_solution(device):
    w, h = weights(), ill_conditioned_hessian()
    sol, q_rtn, rtn, loss_rtn, loss_sol = guarded(w, h, UNDER_DAMPED, device)
    diag = sol["diag"]
    assert diag["solver_mode"] == sol["mode"] != "gptq_default"
    assert diag["gptq_w_sqnr_db"] < 0.0  # the default-damped candidate is the runaway
    assert diag["attempts"][0] == {"mode": "gptq_default", "finite": True, "w_sqnr_db": diag["gptq_w_sqnr_db"],
                                   "loss_ratio_vs_rtn": diag["loss_ratio_vs_rtn"], "passed": False}
    assert diag["rtn_w_sqnr_db"] > 15.0
    # recomputed from the returned tensor, not from the guard's own numbers
    assert G.weight_sqnr_db(w.to(device), sol["q_rot"]) > 15.0
    assert loss_sol <= loss_rtn
    assert diag["final_w_sqnr_db"] > 15.0 and diag["final_loss_ratio_vs_rtn"] <= 1.0
    json.dumps(diag, allow_nan=False)  # lands in v2_gptq_kl.json


@pytest.mark.parametrize("device", DEVICES)
def test_when_no_damping_candidate_passes_the_projection_falls_back_to_rtn(device, monkeypatch):
    monkeypatch.setattr(G, "GUARD_DIAG_DAMP", ())
    monkeypatch.setattr(G, "GUARD_ISO_DAMP", ())
    w, h = weights(), ill_conditioned_hessian()
    sol, q_rtn, rtn, loss_rtn, loss_sol = guarded(w, h, UNDER_DAMPED, device)
    assert sol["mode"] == sol["diag"]["solver_mode"] == "rtn_fallback"
    assert sol["diag"]["final_loss_ratio_vs_rtn"] == 1.0 and loss_sol == loss_rtn
    assert G.weight_sqnr_db(w.to(device), sol["q_rot"]) > 15.0
    for role in ("q_pack", "u_pack", "d_row"):
        assert torch.equal(sol[role].cpu(), rtn[role]), role
    assert torch.equal(sol["d_row"].cpu(), rtn["d_row"])


@pytest.mark.parametrize("device", DEVICES)
def test_a_well_conditioned_layer_is_bit_identical_to_plain_gptq(device):
    w, h = weights(n=64, seed=9), well_conditioned_hessian()
    raw = unguarded(w, h, DEFAULT_DAMP, device)
    sol, *_ = guarded(w, h, DEFAULT_DAMP, device)
    assert sol["mode"] == "gptq_default" and sol["diag"]["attempts"][0]["passed"]
    for role in ("q_pack", "u_pack"):
        assert torch.equal(sol[role].cpu(), raw[role]), role
    assert torch.equal(sol["d_row"].cpu(), raw["d_row"])
    assert torch.equal(sol["q_rot"].cpu(), raw["q"].cpu())


@pytest.mark.parametrize("device", DEVICES)
def test_dead_input_channels_do_not_trip_the_guard(device):
    """A dead channel is zeroed by GPTQ and carries no Hessian weight; it must not count as weight error."""
    w, h = weights(n=64, seed=9), well_conditioned_hessian()
    dead = torch.arange(0, K, 16)
    h[dead, :] = 0.0
    h[:, dead] = 0.0
    raw = unguarded(w, h, DEFAULT_DAMP, device)
    sol, *_ = guarded(w, h, DEFAULT_DAMP, device)
    assert sol["mode"] == "gptq_default"
    assert torch.equal(sol["q_pack"].cpu(), raw["q_pack"]) and torch.equal(sol["u_pack"].cpu(), raw["u_pack"])


def test_rtn_fallback_end_to_end_equals_rtn_and_is_accepted_by_packed_from(tmp_path, monkeypatch):
    """Force every projection through ``rtn_fallback`` in the real quantizer loop, then export with --packed-from."""
    from test_gptq_family_cpu import quantize, random_corpus  # same corpus and runner as the CPU end-to-end test

    monkeypatch.setattr(G, "GUARD_SQNR_MARGIN_DB", -1000.0)  # no candidate can pass
    monkeypatch.setattr(G, "GUARD_DIAG_DAMP", ())
    monkeypatch.setattr(G, "GUARD_ISO_DAMP", ())
    src, tensors = make_llama(tmp_path / "bf16")
    layers, res = quantize(src, tmp_path / "stage", random_corpus(tmp_path / "corpus.pt", 96))

    modes = {st["solver_mode"] for lg in res["layer_logs"].values() for st in lg["stability"].values()}
    assert modes == {"rtn_fallback"}
    assert res["meta"]["stability_guard"]["solver_modes"] == {"rtn_fallback": 14}

    rtn_dir = write_rtn_as_packed(tmp_path / "rtn", tensors, layers=2)
    for layer in range(2):
        with safe_open(str(layers / f"layer_{layer:03d}.safetensors"), "pt") as got, \
                safe_open(str(rtn_dir / f"layer_{layer:02d}.safetensors"), "pt") as want:
            assert set(got.keys()) == set(want.keys())
            for key in want.keys():
                assert torch.equal(got.get_tensor(key), want.get_tensor(key)), key  # byte-identical to quantize_pack
            for name in PROJECTIONS:
                prefix = f"model.layers.{layer}.{name}"
                assert got.metadata()[prefix + ".packed_sha256"] == want.metadata()[prefix + ".packed_sha256"]
                assert got.metadata()[prefix + ".solver_mode"] == "rtn_fallback"
                assert got.metadata()[prefix + ".packed_sha256"] == tensor_manifest.packed_sha256(
                    *(got.get_tensor(f"{prefix}.{role}") for role in ("q_pack", "u_pack", "d_row")))

    out = tmp_path / "export"
    convert(src, out, device="cpu", packed_from=layers)  # raises when a digest, shape or seed does not match
    assert tensor_manifest.verify_manifest(out, pack_unpack=True)["tensor_count"] > 0
    wm = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    ref = quantize_pack_hf_int4(tensors["model.layers.0.mlp.down_proj.weight"], seed=HAD_SEED, device="cpu")
    with safe_open(str(out / wm["model.layers.0.mlp.down_proj.q_pack"]), "pt") as f:
        assert torch.equal(f.get_tensor("model.layers.0.mlp.down_proj.q_pack"), ref["q_pack"])
