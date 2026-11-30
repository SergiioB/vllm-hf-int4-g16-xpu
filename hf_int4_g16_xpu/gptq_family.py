"""Full-H GPTQ ("v2") quantizer for HF-INT4-G16: BF16 checkpoint -> packed layer files + KL scoreboard.

Sequential closed-loop full-Hessian uncentered GPTQ into ``hf_int4_g16/1``: 4-bit symmetric g16
codes, a 4-bit per-group scale code, an fp32 ``d_row`` taken from RTN, sign flips and Had128.
Hessians come from the rotated inputs: each ``addmm_`` accumulates in FP32 on the device, and every
8 micro-batches (8 x 8 x 511 = 32,704 tokens) plus once at the end the partial sum is added into an FP64
host Hessian.  Damping depends on the projection group, the block size is 128.  The loop is sequential
across layers (each layer is calibrated on the outputs of the already quantized layers before it); within
one layer every group sees the inputs of the BF16 layer.  Supported decoder families: Qwen3.5 text (GDN
hybrid) and Llama.  Every projection passes a stability guard against RTN (``GroupSolver``): a runaway GPTQ
solution is retried with stronger damping and finally replaced by the RTN tensors; the outcome is recorded in
``layer_logs[*]["stability"]`` and in the layer file metadata.

What it writes under ``--stage-dir``:
  v2_gptq_layers/layer_NNN.safetensors  packed q_pack/u_pack/d_row per layer; the safetensors metadata
                                        carries {quantizer, had_seed, format_version, and per prefix
                                        src_sha256, packed_sha256, had_block} so that
                                        ``convert_hf_int4_g16.py --packed-from`` can pair each source
                                        weight with its own solution (and refuse a changed weight, an
                                        edited packed tensor or a different Hadamard block)
  v2_gptq_kl.json                       KL, PPL and top-1 agreement against BF16 for four arms
                                        (BF16_reference, RTN_W4A16, V2_GPTQ_W4A16, V2_GPTQ_W4A8)
  v2_gptq_kl_pertoken.npz               per-token KL for every arm
  v2_gptq_resume.pt                     resume file, written every four layers

The RTN control arm is computed in memory with this package's own ``quantize_pack_hf_int4``
(same seed, no BiasCorr).  Build the corpus with ``build_gptq_corpus.py`` first.

    python3 quantize_gptq.py --bf16-dir DIR --stage-dir DIR --corpus corpus.pt [--device xpu:0]
"""
import argparse
import functools
import gc
import hashlib
import inspect
import json
import math
import os
import resource
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors

from .converter import load_index
from .format import (
    FORMAT_VERSION,
    HAD_SEED,
    _q_u_from_logical,
    had_block_for_k,
    make_had128,
    pack_native_words,
    quantize_pack_hf_int4,
    rotate_had_noperm,
    signs_for_k,
)
from .tensor_manifest import packed_sha256, tensor_sha256

QUANTIZER = "full_h_uncentered_gptq_v1"

SEQ_LEN = 512
MB_SEQS = 8
DAMP_BY_GROUP = {
    "attn_in": 0.05,
    "attn_out": 0.05,
    "mlp_in": 0.10,
    "mlp_down": 0.35,
}

# Stability guard (see GroupSolver).  A GPTQ candidate is kept only when it is finite, its Hessian loss is no
# worse than RTN's and its weight SQNR is at most GUARD_SQNR_MARGIN_DB below RTN's.  Otherwise the ladder below
# is walked in order; if nothing passes, the projection falls back to RTN.
# The margin is a runaway detector, not a quality bar: GPTQ minimises Hessian loss, so a healthy solution can
# sit well below RTN in plain weight SQNR.  Measured RTN-minus-GPTQ gaps of healthy layers: 0.3 to 1.95 dB on
# Nanbeige4.3-33B (RTN 22.1 dB), 3.1 dB on the tiny Llama of the pinned test, up to 6.1 dB on synthetic ill
# conditioned Hessians at loss/RTN 0.41.  The runaway layer was 33.6 dB below RTN.  A 2 dB margin rejected
# healthy layers (tiny Llama attn_in) and would have changed the pinned scoreboard.
GUARD_SQNR_MARGIN_DB = 10.0
GUARD_DIAG_DAMP = (0.10, 0.35, 1.0, 3.0)  # per-channel damping: diag(H) *= 1 + d
GUARD_ISO_DAMP = (1.0, 3.0, 10.0)  # isotropic damping: diag(H) += damp * mean(diag(H))
GUARD_DIAG_FLOOR = 1e-6  # x mean(diag(H)), added with the per-channel damping
GUARD_LOSS_STRIP = 1024  # rows per strip when evaluating tr(D H D^T)


def guard_config() -> dict:
    """The guard settings that decide which bytes a layer gets; stored in the resume file and checked on resume."""
    return {"guard_sqnr_margin_db": float(GUARD_SQNR_MARGIN_DB),
            "guard_diag_damps": [float(d) for d in GUARD_DIAG_DAMP],
            "guard_iso_damps": [float(a) for a in GUARD_ISO_DAMP]}

ARMS = ["BF16_reference", "RTN_W4A16", "V2_GPTQ_W4A16", "V2_GPTQ_W4A8"]
BODY_ARMS = [a for a in ARMS if a != "BF16_reference"]


def _sync(device) -> None:
    if torch.device(device).type == "xpu":
        torch.xpu.synchronize()


def _empty_cache(device) -> None:
    if torch.device(device).type == "xpu":
        torch.xpu.empty_cache()


def _device_name(device) -> str:
    dev = torch.device(device)
    return torch.xpu.get_device_name(dev.index or 0) if dev.type == "xpu" else str(dev)


def peak_rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def sha256_ids(rows) -> str:
    return hashlib.sha256(np.asarray(rows, dtype=np.int32).tobytes()).hexdigest()


@functools.lru_cache(maxsize=None)
def _had128_f32(device: str) -> torch.Tensor:
    return make_had128(device, torch.float32)


def unrot_noperm_f32(Xr: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    return ((Xr.float().reshape(-1, 128) @ _had128_f32(str(Xr.device))).reshape(Xr.shape)) * signs.float()


def blk32_paired_ci_windowed(arr_a, arr_b, n_boot=10000, seed=20261125):
    diff = (np.asarray(arr_a, dtype=np.float64) - np.asarray(arr_b, dtype=np.float64)).reshape(4, 511)
    point = float(diff.mean())
    lens = [32] * 15 + [31]
    block_sums = np.zeros((4, 16), dtype=np.float64)
    pos = 0
    for bi, ln in enumerate(lens):
        block_sums[:, bi] = diff[:, pos : pos + ln].sum(axis=1)
        pos += ln
    if pos != 511:
        raise ValueError(f"bootstrap blocks cover {pos} positions, expected 511")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, 16, size=(n_boot, 4, 16))
    flat = block_sums.reshape(-1)[np.arange(4)[None, :, None] * 16 + idx]
    boots = flat.sum(axis=2).mean(axis=1) / 511.0
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "delta_a_minus_b": round(point, 8),
        "ci95_blk32_within_window": [round(float(lo), 8), round(float(hi), 8)],
        "p_a_lt_b_blk32": round(float((boots < 0).mean()), 5),
        "significant": bool(hi < 0.0 or lo > 0.0),
    }


class ShardReader:
    def __init__(self, root: str, max_open: int = 2):
        self.root = root
        self.wmap, _ = load_index(Path(root))
        self.cache = {}
        self.max_open = max_open

    def get(self, key: str) -> torch.Tensor:
        fn = self.wmap[key]
        if fn not in self.cache:
            if len(self.cache) >= self.max_open:
                old = next(iter(self.cache))
                self.cache[old].__exit__(None, None, None)
                del self.cache[old]
            fh = safe_open(os.path.join(self.root, fn), framework="pt", device="cpu")
            fh.__enter__()
            self.cache[fn] = fh
        return self.cache[fn].get_tensor(key)

    def close(self):
        for fh in self.cache.values():
            fh.__exit__(None, None, None)
        self.cache.clear()


@torch.no_grad()
def unpack_hf_int4_fast(q_pack: torch.Tensor, u_pack: torch.Tensor, row_chunk: int = 1024) -> torch.Tensor:
    k8, n = q_pack.shape
    k = k8 * 8
    if tuple(u_pack.shape) != (k // 64, n):
        raise ValueError(f"u_pack shape {tuple(u_pack.shape)} != {(k // 64, n)} for q_pack {tuple(q_pack.shape)}")
    out = torch.empty((n, k), device=q_pack.device, dtype=torch.int8)
    for n0 in range(0, n, row_chunk):
        n1 = min(n0 + row_chunk, n)
        qw = q_pack[:, n0:n1].to(torch.int64) & 0xFFFFFFFF
        qp = torch.empty((k8, n1 - n0, 8), device=q_pack.device, dtype=torch.int16)
        for b in range(4):
            qp[:, :, b] = ((qw >> (8 * b)) & 0xF).to(torch.int16)
            qp[:, :, 4 + b] = ((qw >> (8 * b + 4)) & 0xF).to(torch.int16)
        q = qp.permute(1, 0, 2).reshape(n1 - n0, k) - 8
        uw = u_pack[:, n0:n1].to(torch.int64) & 0xFFFF
        up = torch.empty((k // 64, n1 - n0, 4), device=q_pack.device, dtype=torch.int16)
        for j in range(4):
            up[:, :, j] = ((uw >> (4 * j)) & 0xF).to(torch.int16) + 1
        u = up.repeat_interleave(16, dim=2).permute(1, 0, 2).reshape(n1 - n0, k)
        out[n0:n1] = (q * u).to(torch.int8)
        del qw, qp, q, uw, up, u
    return out


@torch.no_grad()
def live_w4a8_gemm(Xr: torch.Tensor, Wi8_t: torch.Tensor, D_row: torch.Tensor) -> torch.Tensor:
    M, K = Xr.shape
    N = D_row.shape[0]
    sx = Xr.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127.0
    Xi = torch.round(Xr / sx).clamp(-127, 127).to(torch.int8)
    padM = max(32, ((M + 7) // 8) * 8) - M if (M < 32 or M % 8 != 0) else 0
    Xip = F.pad(Xi, (0, 0, 0, padM)) if padM > 0 else Xi
    Yi = torch._int_mm(Xip, Wi8_t)
    if padM > 0:
        Yi = Yi[:M]
    if Yi.shape[1] != N:
        Yi = Yi[:, :N]
    return Yi.float() * (sx * D_row[None, :])


def compute_cholesky_U_cpu_fp64(H_f64: torch.Tensor, damp: float, diag_rel: float = 0.0):
    """Upper Cholesky factor of the damped inverse Hessian.

    ``damp`` is isotropic (``damp * mean_diag`` added to every diagonal entry).  ``diag_rel > 0`` is per-channel:
    every diagonal entry is scaled by ``1 + diag_rel`` and a floor of ``GUARD_DIAG_FLOOR * mean_diag`` is added,
    which tames a few huge outlier channels without over-damping the normal ones.  ``diag_rel == 0`` is the
    unchanged default path.
    """
    H = H_f64.clone()
    dead = torch.diag(H) <= 0.0
    if dead.any():
        H[dead, dead] = 1.0
    mean_diag = float(torch.diag(H).mean().item())
    if mean_diag <= 0.0:
        raise RuntimeError(f"Non-positive Hessian mean diag: {mean_diag}")
    if diag_rel > 0.0:
        H.diagonal().mul_(1.0 + diag_rel)
        H.diagonal().add_(GUARD_DIAG_FLOOR * mean_diag)
    H.diagonal().add_(damp * mean_diag)
    L = torch.linalg.cholesky(H)
    Hi = torch.cholesky_inverse(L)
    U = torch.linalg.cholesky(Hi, upper=True).float()
    del H, L, Hi
    return U, dead


@torch.no_grad()
def gptq_solve(W_rot_xpu: torch.Tensor, U_xpu: torch.Tensor, dead_xpu: torch.Tensor, d_row_xpu: torch.Tensor, bs: int = 128):
    W = W_rot_xpu.clone()
    n, k = W.shape
    ng = k // 16
    if dead_xpu.any():
        W[:, dead_xpu] = 0.0
    Q = torch.empty_like(W)
    q_plus8 = torch.empty((n, k), device=W.device, dtype=torch.uint8)
    u_minus1 = torch.empty((n, ng), device=W.device, dtype=torch.uint8)
    ug = torch.arange(1, 17, device=W.device, dtype=torch.float32)
    sc_all = d_row_xpu[:, None] * ug[None, :]
    for i1 in range(0, k, bs):
        i2 = min(i1 + bs, k)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.empty_like(W1)
        E1 = torch.empty_like(W1)
        U1 = U_xpu[i1:i2, i1:i2]
        u_diag = torch.diag(U1)
        for i in range(i2 - i1):
            col = i1 + i
            if col % 16 == 0:
                g = W1[:, i : i + 16]
                qa = torch.round(g[:, :, None] / sc_all[:, None, :]).clamp(-8.0, 7.0)
                er = (g[:, :, None] - qa * sc_all[:, None, :]).pow(2).sum(dim=1)
                bi = er.argmin(dim=1)
                u_minus1[:, col // 16] = bi.to(torch.uint8)
                u_cur = bi.float() + 1.0
                s_cur = d_row_xpu * u_cur
            w = W1[:, i]
            qi = torch.round(w / s_cur).clamp(-8.0, 7.0)
            q_plus8[:, col] = (qi + 8.0).to(torch.uint8)
            q = (qi * u_cur) * d_row_xpu
            Q1[:, i] = q
            e = (w - q) / u_diag[i]
            W1[:, i:] -= e[:, None] * U1[i, i:][None, :]
            E1[:, i] = e
        Q[:, i1:i2] = Q1
        if i2 < k:
            W[:, i2:] -= E1 @ U_xpu[i1:i2, i2:]
    _sync(W.device)
    return Q, q_plus8, u_minus1


def _finite_or_none(x: float, nd: int = 6):
    return round(float(x), nd) if math.isfinite(x) else None


@torch.no_grad()
def hessian_loss(w: torch.Tensor, q: torch.Tensor, H: torch.Tensor, strip: int = GUARD_LOSS_STRIP) -> float:
    """Exact undamped objective ``tr((w-q) H (w-q)^T)`` in row strips (no [N,K] temporary beyond one strip).

    ``H`` is the FP32 mean Hessian on ``w``'s device.  Strips are summed in FP64 on the host; no FP64 runs on
    the device.
    """
    total = 0.0
    for r0 in range(0, w.shape[0], strip):
        d = w[r0:r0 + strip] - q[r0:r0 + strip]
        total += float(((d @ H).mul_(d)).sum(dim=1).cpu().double().sum().item())
    return total


@torch.no_grad()
def weight_sqnr_db(w: torch.Tensor, q: torch.Tensor, live: torch.Tensor | None = None) -> float:
    """``10 log10(|w|^2 / |w-q|^2)`` over the live columns (dead input channels carry no Hessian weight)."""
    if live is not None:
        w, q = w[:, live], q[:, live]
    num = float(w.pow(2).sum().item())
    den = float((w - q).pow(2).sum().item())
    return 10.0 * math.log10(num / max(den, 1e-30)) if num > 0.0 else float("nan")


class GroupSolver:
    """Full-H GPTQ for the projections of one group, behind a stability guard.

    Plain GPTQ rounds each column under fixed RTN row scales and feeds the rounding error forward through the
    inverse Hessian.  When ``H`` is ill conditioned, clipping at +-128 row scales feeds back and the weights
    run away (Nanbeige4.3-33B layer 19 down_proj: wSQNR -11.5 dB against 22.1 dB for RTN).  Every projection
    is therefore judged against RTN on the exact undamped Hessian loss and on weight SQNR.

    ``solve`` tries the group's default damping first; when it passes, its bytes are exactly those of the
    unguarded solver.  Otherwise it walks ``GUARD_DIAG_DAMP`` then ``GUARD_ISO_DAMP`` and takes the first
    passing candidate, and returns the RTN tensors if none passes.

    Host memory: ``H_mean`` (FP64, CPU) stays alive until ``close()``, which is no more than the peak of the
    Cholesky that already ran on a clone of it.  The FP32 device copy is cast on the host in row chunks, so no
    FP64 tensor ever reaches the device.

    Device memory: ``H_dev`` is FP32 ``K * K * 4`` bytes for the group's lifetime (1.94 GiB at K=22016), on top
    of the default Cholesky factor ``U``.  The first escalation adds one cached ``U`` of the same size, which
    stays alive until ``close()`` even when later projections of the group pass on the default damping.
    """

    def __init__(self, H_mean: torch.Tensor, damp: float, device, log=None):
        self.dev = torch.device(device)
        self.log = log or (lambda msg: print(msg, flush=True))
        self.H_mean = H_mean
        U, dead = compute_cholesky_U_cpu_fp64(H_mean, damp)
        self.U, self.dead = U.to(self.dev), dead.to(self.dev)
        del U
        self.live = None if not bool(dead.any()) else (~self.dead)
        k = H_mean.shape[0]
        self.H_dev = torch.empty((k, k), device=self.dev, dtype=torch.float32)
        for r0 in range(0, k, GUARD_LOSS_STRIP):
            self.H_dev[r0:r0 + GUARD_LOSS_STRIP] = H_mean[r0:r0 + GUARD_LOSS_STRIP].float().to(self.dev)
        self._esc = None  # (mode, U, dead) of the last escalated candidate, shared by the group's projections

    def close(self) -> None:
        self.U = self.dead = self.H_dev = self.H_mean = self._esc = None
        _empty_cache(self.dev)

    def _ladder(self):
        for d in GUARD_DIAG_DAMP:
            yield f"gptq_diag_damp_{d:g}", 0.0, d
        for a in GUARD_ISO_DAMP:
            yield f"gptq_iso_damp_{a:g}", a, 0.0

    def _factor(self, mode: str, damp: float, diag_rel: float):
        if self._esc is None or self._esc[0] != mode:
            self._esc = None
            U, dead = compute_cholesky_U_cpu_fp64(self.H_mean, damp, diag_rel)
            self._esc = (mode, U.to(self.dev), dead.to(self.dev))
            del U
        return self._esc[1], self._esc[2]

    def solve(self, w_rot: torch.Tensor, d_rtn: torch.Tensor, q_rtn: torch.Tensor, rtn: dict, label: str = "") -> dict:
        """``q_rtn`` is the dequantized RTN weight (rotated domain) and ``rtn`` its packed tensors on the CPU.

        Returns ``q_rot`` (dequantized chosen solution), ``q_pack``, ``u_pack``, ``d_row`` (on the device) and
        ``diag`` (JSON-safe stability record).
        """
        rtn_sq = weight_sqnr_db(w_rot, q_rtn, self.live)
        rtn_loss = hessian_loss(w_rot, q_rtn, self.H_dev)
        attempts = []

        def attempt(mode, U, dead):
            Q, q_plus8, u_minus1 = gptq_solve(w_rot, U, dead, d_rtn, bs=128)
            finite = bool(torch.isfinite(Q).all().item())
            sq = weight_sqnr_db(w_rot, Q, self.live) if finite else float("nan")
            loss = hessian_loss(w_rot, Q, self.H_dev) if finite else float("nan")
            ok = finite and loss <= rtn_loss and sq >= rtn_sq - GUARD_SQNR_MARGIN_DB
            ratio = loss / rtn_loss if rtn_loss > 0.0 else (1.0 if loss <= 0.0 else float("inf"))
            attempts.append({"mode": mode, "finite": finite, "w_sqnr_db": _finite_or_none(sq, 3),
                             "loss_ratio_vs_rtn": _finite_or_none(ratio), "passed": bool(ok)})
            return ok, (Q, q_plus8, u_minus1)

        ok, sol = attempt("gptq_default", self.U, self.dead)
        mode = "gptq_default"
        if not ok:
            first = attempts[0]
            self.log(f"[GUARD] {label}: default damping fails (wSQNR {first['w_sqnr_db']} dB vs RTN {rtn_sq:.2f} dB, "
                     f"loss/RTN {first['loss_ratio_vs_rtn']}); walking the damping ladder")
            del sol
            for mode, damp, diag_rel in self._ladder():
                U, dead = self._factor(mode, damp, diag_rel)
                ok, sol = attempt(mode, U, dead)
                if ok:
                    break
                del sol
            if not ok:
                self._esc = None
                mode = "rtn_fallback"
                self.log(f"[GUARD] {label}: every damping candidate fails; falling back to RTN")
            else:
                self.log(f"[GUARD] {label}: accepted {mode} (wSQNR {attempts[-1]['w_sqnr_db']} dB, "
                         f"loss/RTN {attempts[-1]['loss_ratio_vs_rtn']})")

        if ok:
            Q, q_plus8, u_minus1 = sol
            q_pack, u_pack = pack_native_words(q_plus8, u_minus1)
            out = {"q_rot": Q, "q_pack": q_pack, "u_pack": u_pack, "d_row": d_rtn}
            final = attempts[-1]
        else:
            out = {"q_rot": q_rtn, "q_pack": rtn["q_pack"], "u_pack": rtn["u_pack"], "d_row": rtn["d_row"].to(self.dev)}
            final = {"w_sqnr_db": _finite_or_none(rtn_sq, 3), "loss_ratio_vs_rtn": 1.0}
        out["mode"] = mode
        out["diag"] = {
            "solver_mode": mode,
            "rtn_w_sqnr_db": _finite_or_none(rtn_sq, 3),
            "gptq_w_sqnr_db": attempts[0]["w_sqnr_db"],
            "loss_ratio_vs_rtn": attempts[0]["loss_ratio_vs_rtn"],
            "final_w_sqnr_db": final["w_sqnr_db"],
            "final_loss_ratio_vs_rtn": final["loss_ratio_vs_rtn"],
            "attempts": attempts if mode != "gptq_default" else attempts[:1],
        }
        return out


def group_for_proj(pname: str) -> str:
    if pname in ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a", "linear_attn.in_proj_b",
                 "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
        return "attn_in"
    if pname in ("linear_attn.out_proj", "self_attn.o_proj"):
        return "attn_out"
    if pname in ("mlp.gate_proj", "mlp.up_proj"):
        return "mlp_in"
    if pname == "mlp.down_proj":
        return "mlp_down"
    raise ValueError(f"Unknown projection {pname}")


def set_w4a16_forward(m: nn.Module, weight: torch.Tensor, bias_corr: torch.Tensor | None = None):
    def _fwd(x):
        if bias_corr is None:
            return F.linear(x, weight, None)
        return (F.linear(x, weight, None).float() + bias_corr.unsqueeze(0)).to(x.dtype)
    m.forward = _fwd


def set_w4a8_forward(m: nn.Module, wi8_t: torch.Tensor, drow: torch.Tensor, signs: torch.Tensor, bias_corr: torch.Tensor | None = None):
    def _fwd(x):
        sh = x.shape
        x2 = x.reshape(-1, sh[-1])
        xr = rotate_had_noperm(x2.float(), signs)
        y = live_w4a8_gemm(xr, wi8_t, drow)
        if bias_corr is not None:
            y = y + bias_corr.unsqueeze(0)
        return y.to(x.dtype).reshape(*sh[:-1], drow.shape[0])
    m.forward = _fwd


def load_arch(cfg_raw: dict):
    """(config class, model class, text config dict, weight prefix, mrope) per supported family."""
    text = cfg_raw.get("text_config")
    if text is not None and text.get("model_type") == "qwen3_5_text":
        from transformers import Qwen3_5TextConfig, Qwen3_5TextModel
        return Qwen3_5TextConfig, Qwen3_5TextModel, text, "model.language_model.", True
    if cfg_raw.get("model_type") == "llama":
        from transformers import LlamaConfig, LlamaModel
        return LlamaConfig, LlamaModel, cfg_raw, "model.", False
    raise SystemExit(f"unsupported model_type {cfg_raw.get('model_type')!r}: add an adapter to load_arch()")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bf16-dir", required=True, help="source checkpoint: config.json, index and BF16 safetensors")
    ap.add_argument("--stage-dir", required=True, help="output folder (layer files, KL json, resume file)")
    ap.add_argument("--corpus", required=True, help="corpus.pt written by build_gptq_corpus.py")
    ap.add_argument("--device", default="xpu:0", help="xpu:0 for a real run, cpu for a tiny model")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    DEV = torch.device(args.device)
    BF16_DIR = args.bf16_dir
    STAGE_DIR = Path(args.stage_dir)
    CORPUS_PT = Path(args.corpus)
    LAYER_OUT_DIR = STAGE_DIR / "v2_gptq_layers"
    RESUME_PT = STAGE_DIR / "v2_gptq_resume.pt"
    OUT_JSON = STAGE_DIR / "v2_gptq_kl.json"
    t0_all = time.perf_counter()
    print(f"[INFO] V2 family GPTQ starting on {DEV} ({_device_name(DEV)})", flush=True)
    LAYER_OUT_DIR.mkdir(parents=True, exist_ok=True)
    corpus = torch.load(CORPUS_PT, map_location="cpu", weights_only=True)
    wt_eval_rows = corpus["wt_eval_rows"]
    code_eval_rows = corpus["code_eval_rows"]
    cal_rows = corpus["cal_rows"]
    meta = corpus["meta"]
    for name, rows in (("wt_eval", wt_eval_rows), ("code_eval", code_eval_rows), ("cal", cal_rows)):
        if sha256_ids(rows) != meta[f"{name}_sha256"]:
            raise ValueError(f"corpus {name} rows do not match meta {name}_sha256: tampered or mixed corpus file")
    if meta["overlap_wt2_eval_6gram"] != 0 or meta["overlap_code_eval_6gram"] != 0:
        raise ValueError("corpus meta reports 6-gram overlap between calibration and evaluation text")

    BF = ShardReader(BF16_DIR, max_open=2)
    cfg_raw = json.load(open(os.path.join(BF16_DIR, "config.json")))
    Cfg, Model, text_cfg, P, mrope = load_arch(cfg_raw)
    full_cfg = Cfg(**text_cfg)
    full_cfg._attn_implementation = "sdpa"
    num_layers = int(full_cfg.num_hidden_layers)
    layer_types = list(getattr(full_cfg, "layer_types", None) or ["full_attention"] * num_layers)

    tiny_cfg_dict = dict(text_cfg)
    tiny_cfg_dict["num_hidden_layers"] = 1
    if "layer_types" in tiny_cfg_dict:
        tiny_cfg_dict["layer_types"] = layer_types[:1]
    tiny_cfg = Cfg(**tiny_cfg_dict)
    tiny_cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        shell = Model(tiny_cfg)
    LayerCls = type(shell.layers[0])
    qmod = inspect.getmodule(Model)
    create_causal_mask = qmod.create_causal_mask
    create_recurrent_attention_mask = getattr(qmod, "create_recurrent_attention_mask", None)
    rotary_emb = type(shell.rotary_emb)(config=full_cfg, device=DEV)
    norm_mod = type(shell.norm)(full_cfg.hidden_size, eps=full_cfg.rms_norm_eps)
    norm_mod.load_state_dict({"weight": BF.get(P + "norm.weight")})
    norm_mod = norm_mod.to(device=DEV, dtype=torch.bfloat16).eval()
    del shell
    head_key = P + "embed_tokens.weight" if getattr(full_cfg, "tie_word_embeddings", False) else "lm_head.weight"

    def make_ctx(B: int):
        dummy = torch.empty((B, SEQ_LEN, full_cfg.hidden_size), device=DEV, dtype=torch.bfloat16)
        if mrope:  # Qwen3.5: text positions plus three rotary sections
            pos4 = torch.arange(SEQ_LEN, device=DEV).view(1, 1, -1).expand(4, B, -1)
            tp, pe = pos4[0], rotary_emb(dummy, pos4[1:])
        else:
            tp = torch.arange(SEQ_LEN, device=DEV).view(1, -1).expand(B, -1)
            pe = rotary_emb(dummy, tp)
        mk = {"config": full_cfg, "inputs_embeds": dummy, "attention_mask": None, "past_key_values": None, "position_ids": tp}
        masks = {"full_attention": create_causal_mask(**mk)}
        if create_recurrent_attention_mask is not None:
            masks["linear_attention"] = create_recurrent_attention_mask(**mk)
        del dummy
        return tp, pe, masks

    ctx_eval = make_ctx(4)
    ctx_mb = make_ctx(MB_SEQS)
    sign_cache = {}

    def get_signs(k: int):
        if k not in sign_cache:
            sign_cache[k] = signs_for_k(k, HAD_SEED, DEV)
        return sign_cache[k]

    n_cal = len(cal_rows)
    if n_cal % MB_SEQS:
        raise ValueError(f"{n_cal} calibration rows is not a multiple of {MB_SEQS}; a tail would be dropped")
    if RESUME_PT.is_file():
        print(f"[RESUME] Loading checkpoint {RESUME_PT}", flush=True)
        ck = torch.load(RESUME_PT, map_location="cpu", weights_only=True)
        if ck["cal_sha256"] != meta["cal_sha256"]:
            raise ValueError("resume file belongs to another corpus")
        if ck.get("guard") != guard_config():
            raise ValueError(f"resume file was written with guard settings {ck.get('guard')!r} (None = before the "
                             f"stability guard), this run uses {guard_config()!r}; start a new stage dir")
        start_layer = int(ck["next_layer"])
        h_cal_cpu = ck["h_cal_cpu"]
        bf16_states = {d: ck["bf16_states"][d].to(DEV) for d in ("wt2", "code")}
        states = {a: {d: ck["states"][a][d].to(DEV) for d in ("wt2", "code")} for a in BODY_ARMS}
        layer_logs = ck["layer_logs"]
        quantized_count = int(ck["quantized_count"])
        del ck
        gc.collect()
    else:
        start_layer = 0
        with torch.no_grad():
            emb_w = BF.get(P + "embed_tokens.weight").to(device=DEV, dtype=torch.bfloat16)
            wt_ids = torch.tensor(wt_eval_rows, dtype=torch.long, device=DEV)
            cd_ids = torch.tensor(code_eval_rows, dtype=torch.long, device=DEV)
            cal_ids = torch.tensor(cal_rows, dtype=torch.long)
            bf16_states = {"wt2": F.embedding(wt_ids, emb_w), "code": F.embedding(cd_ids, emb_w)}
            states = {a: {"wt2": bf16_states["wt2"].clone(), "code": bf16_states["code"].clone()} for a in BODY_ARMS}
            h_cal_cpu = torch.empty((n_cal, SEQ_LEN, full_cfg.hidden_size), dtype=torch.bfloat16, device="cpu")
            for s0 in range(0, n_cal, 32):
                s1 = min(s0 + 32, n_cal)
                h_cal_cpu[s0:s1] = F.embedding(cal_ids[s0:s1].to(DEV), emb_w).cpu()
            del emb_w, wt_ids, cd_ids, cal_ids
            _empty_cache(DEV)
        layer_logs = {}
        quantized_count = 0

    for lidx in range(start_layer, num_layers):
        tl0 = time.perf_counter()
        with torch.device("meta"):
            layer = LayerCls(full_cfg, lidx)
        layer = layer.to_empty(device="cpu")
        prefix = f"{P}layers.{lidx}."
        sd = {pname: BF.get(prefix + pname) for pname in layer.state_dict().keys()}
        layer.load_state_dict(sd, strict=True)
        layer = layer.to(device=DEV, dtype=torch.bfloat16).eval()
        ltype = layer_types[lidx]
        linears = [(n, m) for n, m in layer.named_modules() if isinstance(m, nn.Linear)]
        src_sha = {n: tensor_sha256(sd[n + ".weight"]) for n, _ in linears}
        src_cpu = {n: sd[n + ".weight"] for n, _ in linears}
        del sd

        def run_layer(h_in, ctx):
            tp, pe, masks = ctx
            out = layer(h_in, position_embeddings=pe, attention_mask=masks[ltype], position_ids=tp, past_key_values=None, use_cache=False)
            return out[0] if isinstance(out, tuple) else out

        # 1) BF16 reference eval stream
        with torch.no_grad():
            for dom in ("wt2", "code"):
                bf16_states[dom] = run_layer(bf16_states[dom], ctx_eval)

        orig_fwd = {n: m.forward for n, m in linears}
        mods = dict(linears)
        group_to_projs = {}
        group_rep = {}
        for n, m in linears:
            if m.in_features % 128:
                raise ValueError(f"{prefix}{n}: K={m.in_features} is not Had128 (format /1 only here)")
            g = group_for_proj(n)
            group_to_projs.setdefault(g, []).append(n)
            group_rep.setdefault(g, n)

        # 2) Closed-loop FP64 Hessians on h_cal_cpu (inputs of the BF16 layer, rotated)
        H_gpu, H_cpu, tok_cnt = {}, {}, {}
        for g, rep_n in group_rep.items():
            k = mods[rep_n].in_features
            H_gpu[g] = torch.zeros((k, k), device=DEV, dtype=torch.float32)
            H_cpu[g] = torch.zeros((k, k), device="cpu", dtype=torch.float64)
            tok_cnt[g] = 0

        hooks = []
        for g, rep_n in group_rep.items():
            def _mk_hook(gn, k):
                def _h(_m, inp):
                    x = inp[0].detach()[:, 1:, :].reshape(-1, k).float()
                    xr = rotate_had_noperm(x, get_signs(k))
                    H_gpu[gn].addmm_(xr.T, xr)
                    tok_cnt[gn] += int(xr.shape[0])
                return _h
            hooks.append(mods[rep_n].register_forward_pre_hook(_mk_hook(g, mods[rep_n].in_features)))

        with torch.no_grad():
            for mb in range(1, n_cal // MB_SEQS + 1):
                s0, s1 = (mb - 1) * MB_SEQS, mb * MB_SEQS
                _ = run_layer(h_cal_cpu[s0:s1].to(DEV), ctx_mb)
                if mb % 8 == 0:
                    for g in H_gpu:
                        H_cpu[g].add_(H_gpu[g].cpu().double())
                        H_gpu[g].zero_()
        for g in H_gpu:
            H_cpu[g].add_(H_gpu[g].cpu().double())
        for h in hooks:
            h.remove()
        del H_gpu, hooks
        _empty_cache(DEV)

        # 3) RTN control (plugin converter recipe) and Full-H GPTQ for every linear of this layer
        gptq_w_bf16, gptq_wi8_t, gptq_drow, rtn_w_bf16 = {}, {}, {}, {}
        layer_save_tensors, layer_meta, layer_w_sqnr = {}, {}, {}
        layer_stability = {}
        for g in [x for x in ("attn_in", "attn_out", "mlp_in", "mlp_down") if x in group_to_projs]:
            H_mean = H_cpu[g] / float(tok_cnt[g])
            H_cpu[g] = None
            solver = GroupSolver(H_mean, DAMP_BY_GROUP[g], DEV)

            with torch.no_grad():
                for pname in group_to_projs[g]:
                    k = mods[pname].in_features
                    signs = get_signs(k)
                    rp = quantize_pack_hf_int4(src_cpu[pname], seed=HAD_SEED, device=DEV)
                    wi8_r = unpack_hf_int4_fast(rp["q_pack"].to(DEV), rp["u_pack"].to(DEV))
                    q_rtn = wi8_r.float() * rp["d_row"].to(DEV)[:, None]
                    rtn_w_bf16[pname] = unrot_noperm_f32(q_rtn, signs).to(torch.bfloat16)
                    del wi8_r

                    w_rot = rotate_had_noperm(mods[pname].weight.detach().float(), signs)
                    _, _, d_rtn = _q_u_from_logical(w_rot)
                    sol = solver.solve(w_rot, d_rtn, q_rtn, rp, label=f"L{lidx}.{pname}")
                    Q_rot, q_pack, u_pack, d_sel = sol["q_rot"], sol["q_pack"], sol["u_pack"], sol["d_row"]
                    del rp, q_rtn
                    wi8 = unpack_hf_int4_fast(q_pack.to(DEV), u_pack.to(DEV))
                    Q_rt = wi8.float() * d_sel[:, None]
                    rt_diff = float((Q_rot - Q_rt).abs().max().item())
                    if rt_diff != 0.0:
                        raise ValueError(f"L{lidx}.{pname} pack roundtrip diff {rt_diff}")
                    layer_w_sqnr[pname] = round(10.0 * math.log10(
                        float(w_rot.pow(2).sum().item()) / max(float((w_rot - Q_rt).pow(2).sum().item()), 1e-30)), 3)
                    layer_stability[pname] = sol["diag"]

                    gptq_w_bf16[pname] = unrot_noperm_f32(Q_rt, signs).to(torch.bfloat16)
                    gptq_wi8_t[pname] = wi8.t().contiguous()
                    gptq_drow[pname] = d_sel
                    full_k = prefix + pname
                    layer_save_tensors[full_k + ".q_pack"] = q_pack.cpu().contiguous()
                    layer_save_tensors[full_k + ".u_pack"] = u_pack.cpu().contiguous()
                    layer_save_tensors[full_k + ".d_row"] = d_sel.detach().cpu().float().contiguous()
                    layer_meta[full_k + ".src_sha256"] = src_sha[pname]
                    layer_meta[full_k + ".packed_sha256"] = packed_sha256(
                        layer_save_tensors[full_k + ".q_pack"], layer_save_tensors[full_k + ".u_pack"],
                        layer_save_tensors[full_k + ".d_row"])
                    layer_meta[full_k + ".had_block"] = str(had_block_for_k(k))
                    layer_meta[full_k + ".solver_mode"] = sol["mode"]
                    quantized_count += 1
                    del w_rot, Q_rot, Q_rt, wi8, sol

            solver.close()
            del solver, H_mean
            _empty_cache(DEV)
        del src_cpu

        st_path = LAYER_OUT_DIR / f"layer_{lidx:03d}.safetensors"
        st_tmp = LAYER_OUT_DIR / f"layer_{lidx:03d}.safetensors.tmp"
        save_safetensors(layer_save_tensors, str(st_tmp),
                         metadata={"quantizer": QUANTIZER, "had_seed": str(HAD_SEED),
                                   "format_version": FORMAT_VERSION, **layer_meta})
        os.replace(st_tmp, st_path)
        del layer_save_tensors

        # 4) Closed-loop update of h_cal_cpu through the quantized (W4A16) layer, then the eval arms
        with torch.no_grad():
            for n, m in linears:
                set_w4a16_forward(m, gptq_w_bf16[n], None)
            for s0 in range(0, n_cal, MB_SEQS):
                s1 = s0 + MB_SEQS
                hb = run_layer(h_cal_cpu[s0:s1].to(DEV), ctx_mb)
                h_cal_cpu[s0:s1] = hb.cpu()
                del hb
            for dom in ("wt2", "code"):
                states["V2_GPTQ_W4A16"][dom] = run_layer(states["V2_GPTQ_W4A16"][dom], ctx_eval)
            for n, m in linears:
                set_w4a8_forward(m, gptq_wi8_t[n], gptq_drow[n], get_signs(m.in_features), None)
            for dom in ("wt2", "code"):
                states["V2_GPTQ_W4A8"][dom] = run_layer(states["V2_GPTQ_W4A8"][dom], ctx_eval)
            for n, m in linears:
                set_w4a16_forward(m, rtn_w_bf16[n], None)
            for dom in ("wt2", "code"):
                states["RTN_W4A16"][dom] = run_layer(states["RTN_W4A16"][dom], ctx_eval)
            for n, m in linears:
                m.forward = orig_fwd[n]
            del gptq_w_bf16, gptq_wi8_t, gptq_drow, rtn_w_bf16

        dt = round(time.perf_counter() - tl0, 2)
        layer_logs[f"L{lidx:03d}"] = {"wall_s": dt, "type": ltype, "n_linears": len(linears), "w_sqnr_db": layer_w_sqnr,
                                       "stability": layer_stability}
        print(f"[L{lidx+1:02d}/{num_layers}] {dt:6.1f}s ({ltype:16s}) down_wSQNR={layer_w_sqnr.get('mlp.down_proj', float('nan')):5.2f} "
              f"guard_nondefault={sum(v['solver_mode'] != 'gptq_default' for v in layer_stability.values())} "
              f"RSS={peak_rss_gib():5.2f}GiB elapsed={time.perf_counter()-t0_all:7.1f}s", flush=True)

        del layer, linears, orig_fwd, mods, H_cpu
        gc.collect()
        _empty_cache(DEV)

        if (lidx + 1) % 4 == 0 or (lidx + 1) == num_layers:
            tmp_ck = str(RESUME_PT) + ".tmp"
            torch.save({
                "next_layer": lidx + 1,
                "cal_sha256": meta["cal_sha256"],
                "guard": guard_config(),
                "h_cal_cpu": h_cal_cpu,
                "bf16_states": {d: bf16_states[d].cpu() for d in ("wt2", "code")},
                "states": {a: {d: states[a][d].cpu() for d in ("wt2", "code")} for a in BODY_ARMS},
                "layer_logs": layer_logs,
                "quantized_count": quantized_count,
            }, tmp_ck)
            os.replace(tmp_ck, RESUME_PT)

    expected = sum(v["n_linears"] for v in layer_logs.values())
    if len(layer_logs) != num_layers or quantized_count != expected:
        raise ValueError(f"layer count {len(layer_logs)} (want {num_layers}) or module count "
                         f"{quantized_count} (want {expected}) is wrong")
    solver_mode_counts: dict[str, int] = {}
    for lg in layer_logs.values():
        for st in lg["stability"].values():
            solver_mode_counts[st["solver_mode"]] = solver_mode_counts.get(st["solver_mode"], 0) + 1
    del h_cal_cpu
    gc.collect()

    # Final true-causal WT2 & Code KL vs BF16, PPL, top-1 agreement, paired 32-token block bootstrap
    print("\n=== FINAL 2x2044-token true-causal KL evaluation ===", flush=True)
    lm_head_w = BF.get(head_key).to(device=DEV, dtype=torch.bfloat16)
    ref_norm = {dom: norm_mod(bf16_states[dom]).cpu() for dom in ("wt2", "code")}
    targets = {
        "wt2": torch.tensor([t for ch in wt_eval_rows for t in ch[1:]], dtype=torch.long, device=DEV),
        "code": torch.tensor([t for ch in code_eval_rows for t in ch[1:]], dtype=torch.long, device=DEV),
    }
    NTOK = 2044
    kl_arr = {dom: {a: np.zeros(NTOK, dtype=np.float64) for a in ARMS} for dom in ("wt2", "code")}
    nll_arr = {dom: {a: np.zeros(NTOK, dtype=np.float64) for a in ARMS} for dom in ("wt2", "code")}
    top_arr = {dom: {a: np.zeros(NTOK, dtype=np.float64) for a in ARMS} for dom in ("wt2", "code")}

    with torch.no_grad():
        body_norm = {a: {dom: norm_mod(states[a][dom]) for dom in ("wt2", "code")} for a in BODY_ARMS}
        for dom in ("wt2", "code"):
            hb = ref_norm[dom].to(DEV)[:, :-1, :].reshape(-1, full_cfg.hidden_size)
            tgt = targets[dom]
            hidden_flat = {"BF16_reference": hb}
            for a in BODY_ARMS:
                hidden_flat[a] = body_norm[a][dom][:, :-1, :].reshape(-1, full_cfg.hidden_size)
            bs = 64
            for i0 in range(0, NTOK, bs):
                i1 = min(i0 + bs, NTOK)
                idx = torch.arange(i1 - i0, device=DEV)
                ref_logits = F.linear(hb[i0:i1], lm_head_w).float()
                ref_logp = F.log_softmax(ref_logits, dim=-1)
                ref_p = ref_logp.exp()
                ref_top1 = ref_logits.argmax(dim=-1)
                nll_arr[dom]["BF16_reference"][i0:i1] = (-ref_logp[idx, tgt[i0:i1]]).cpu().numpy()
                top_arr[dom]["BF16_reference"][i0:i1] = 1.0
                for a in BODY_ARMS:
                    logits = F.linear(hidden_flat[a][i0:i1], lm_head_w).float()
                    logp = F.log_softmax(logits, dim=-1)
                    kl_arr[dom][a][i0:i1] = (ref_p * (ref_logp - logp)).sum(dim=-1).cpu().numpy()
                    nll_arr[dom][a][i0:i1] = (-logp[idx, tgt[i0:i1]]).cpu().numpy()
                    top_arr[dom][a][i0:i1] = (logits.argmax(dim=-1) == ref_top1).float().cpu().numpy()

    results = {a: {dom: {
        "kl": round(float(kl_arr[dom][a].mean()), 8),
        "nll": round(float(nll_arr[dom][a].mean()), 8),
        "ppl": round(float(math.exp(nll_arr[dom][a].mean())), 5),
        "top1_agreement": round(float(top_arr[dom][a].mean()), 6),
    } for dom in ("wt2", "code")} for a in ARMS}
    comparisons = [("V2_GPTQ_W4A16", "RTN_W4A16"), ("V2_GPTQ_W4A8", "RTN_W4A16"), ("V2_GPTQ_W4A8", "V2_GPTQ_W4A16")]
    paired = {f"{a}_minus_{b}": {dom: blk32_paired_ci_windowed(kl_arr[dom][a], kl_arr[dom][b]) for dom in ("wt2", "code")}
              for a, b in comparisons}
    out = {
        "experiment": "V2 family run: sequential closed-loop Full-H uncentered GPTQ into hf_int4_g16/1",
        "meta": {
            "bf16_dir": Path(BF16_DIR).name,
            "architectures": cfg_raw.get("architectures"),
            "num_layers": num_layers,
            "device_name": _device_name(DEV),
            "format_version": "hf_int4_g16/1 (xe2_dpas_native_v1)",
            "quantizer": QUANTIZER,
            "quantized_modules_count": quantized_count,
            "damp_by_group": DAMP_BY_GROUP,
            "stability_guard": {"sqnr_margin_db": GUARD_SQNR_MARGIN_DB, "diag_damp_ladder": list(GUARD_DIAG_DAMP),
                                "iso_damp_ladder": list(GUARD_ISO_DAMP), "diag_floor": GUARD_DIAG_FLOOR,
                                "solver_modes": solver_mode_counts},
            "corpus": meta,
            "peak_rss_gib": round(peak_rss_gib(), 3),
            "elapsed_sec": round(time.perf_counter() - t0_all, 2),
        },
        "results": results,
        "paired_blk32_bootstrap_95ci": paired,
        "layer_logs": layer_logs,
    }
    tmp = str(OUT_JSON) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    os.replace(tmp, OUT_JSON)
    np.savez_compressed(STAGE_DIR / "v2_gptq_kl_pertoken.npz",
                        **{f"{dom}__{a}": kl_arr[dom][a] for dom in ("wt2", "code") for a in ARMS})

    print("\n=== V2 FAMILY CAUSAL SCOREBOARD ===", flush=True)
    for a in ARMS:
        r = results[a]
        print(f"  {a:16s} | WT2 KL={r['wt2']['kl']:.6f} PPL={r['wt2']['ppl']:7.3f} T1={r['wt2']['top1_agreement']*100:5.2f}% "
              f"| CODE KL={r['code']['kl']:.6f} PPL={r['code']['ppl']:7.3f} T1={r['code']['top1_agreement']*100:5.2f}%", flush=True)
    BF.close()
    print(f"[DONE] finished in {time.perf_counter()-t0_all:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
