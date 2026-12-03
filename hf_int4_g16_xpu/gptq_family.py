"""Full-H GPTQ ("v2") quantizer for HF-INT4-G16: BF16 checkpoint -> packed layer files + KL scoreboard.

Sequential closed-loop full-Hessian uncentered GPTQ into ``hf_int4_g16/1`` (dense Had128 only) or
``hf_int4_g16/2`` (any Had64 projection or routed experts): 4-bit symmetric g16 codes, a 4-bit per-group
scale code, an fp32 ``d_row`` taken from RTN, sign flips and a Hadamard block per projection
(128 when ``K % 128 == 0``, else 64; any other width is not quantized).
Hessians come from the rotated inputs: each ``addmm_`` accumulates in FP32 on the device, and every
8 micro-batches (8 x 8 x 511 = 32,704 tokens) plus once at the end the partial sum is added into an FP64
host Hessian.  Damping depends on the projection group, the GPTQ block size is 128.  The loop is sequential
across layers (each layer is calibrated on the outputs of the already quantized layers before it); within
one layer every group sees the inputs of the BF16 layer.  Supported decoder families: Qwen3.5 text (GDN
hybrid), Llama, and the routed-MoE families Gemma-4 text (sliding/full attention, ``attention_k_eq_v``, dense
MLP plus routed experts), OLMoE, Qwen3-MoE and Qwen3.5-MoE.  Every projection passes a stability guard against
RTN (``GroupSolver``): a runaway GPTQ solution is retried with stronger damping and finally replaced by the RTN
tensors; the outcome is recorded in ``layer_logs[*]["stability"]`` and in the layer file metadata.

Routed experts (``gptq_moe``): each expert gets its own Hessians from the tokens routed to it (``gate``/``up``
share ``H_in[e]``, ``down`` has ``H_down[e]``) and goes through the same guard.  An expert with fewer than
``--min-expert-tokens`` routed tokens (default ``auto``: ``max(64, hidden_size)``, so an under-determined Hessian
never reaches GPTQ unless asked to) is written as RTN with solver mode ``rtn_cold_expert``.  Routers and
every tensor matching ``--skip-patterns`` (default: the converter's) stay in BF16, as do projections whose
width fits no Hadamard block.  ``--chat-eval FILE`` adds the ``ood_chat`` KL domain from a standalone file of
chat-templated rows (``build_gptq_corpus.py --chat-prompts``); the pinned corpus is never modified.

What it writes under ``--stage-dir``:
  v2_gptq_layers/layer_NNN.safetensors  packed q_pack/u_pack/d_row per layer (experts: <ns>.<e>.<proj>.
                                        qweight/scales/scale_super); the safetensors metadata
                                        carries {quantizer, had_seed, format_version, and per prefix
                                        src_sha256, packed_sha256, had_block, solver_mode} so that
                                        ``convert_hf_int4_g16.py --packed-from`` can pair each source
                                        weight with its own solution (and refuse a changed weight, an
                                        edited packed tensor or a different Hadamard block)
  v2_gptq_kl.json                       KL, PPL and top-1 agreement against BF16 for four arms, per domain
                                        (BF16_reference, RTN_W4A16, V2_GPTQ_W4A16, V2_GPTQ_W4A8)
  v2_gptq_kl_pertoken.npz               per-token KL for every arm
  v2_gptq_resume.pt                     resume file, written every four layers; pins the guard settings (with
                                        the diagonal floor and per-group damping), the model, layer count,
                                        device type, eval-set digests and, for MoE or chat evaluation, the
                                        run settings

The RTN control arm is computed in memory with this package's own ``quantize_pack_hf_int4``
(same seed, no BiasCorr).  Build the corpus with ``build_gptq_corpus.py`` first.

    python3 quantize_gptq.py --bf16-dir DIR --stage-dir DIR --corpus corpus.pt [--device xpu:0]
                             [--min-expert-tokens auto|N] [--chat-eval chat_eval.pt] [--skip-patterns ...]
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

from .calibration import KNOWN_LAYER_TYPES, build_rotary_emb, embed_scale_of
from . import gptq_corpus
from .converter import (
    DEFAULT_SKIP,
    metadata_reader,
    decoder_linear_eligibility,
    dry_run_layer_mapping,
    load_index,
    should_skip,
)
from .experts_source import require_packable, scan_experts
from .format import (
    EXPERT_PROJECTIONS,
    EXPERT_TENSOR_SUFFIXES,
    FORMAT_VERSION,
    FORMAT_VERSION_V2,
    HAD_SEED,
    _q_u_from_logical,
    had_block_for_k,
    make_hadamard,
    pack_native_words,
    quantize_pack_hf_int4,
    rotate_had_noperm,
    signs_for_k,
)
from .gptq_moe import (
    COLD_EXPERT_MODE,
    MIN_EXPERT_TOKENS_AUTO,
    ExpertHessians,
    expert_hessian_gib,
    is_experts_module,
    parse_min_expert_tokens,
    resolve_min_expert_tokens,
    w4a8_experts_forward,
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
            "guard_iso_damps": [float(a) for a in GUARD_ISO_DAMP],
            "guard_diag_floor": float(GUARD_DIAG_FLOOR),
            "damp_by_group": {name: float(d) for name, d in DAMP_BY_GROUP.items()}}


def _solver_code_sha256() -> str:
    """Digest of the solver modules so a resume refuses to mix generations after a code edit."""
    pkg_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for name in ("format.py", "gptq_family.py", "gptq_moe.py"):
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update((pkg_dir / name).read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def resume_pins(*, architectures, num_layers: int, config_sha256: str, device_type: str, meta: dict) -> dict:
    """Run facts that decide the bytes of every layer besides the guard and the run settings: the model, the device,
    the quantizer code, and the eval sets the KL scoreboard is scored on.  Stored in the resume file and checked on resume."""
    return {"architectures": list(architectures or []), "num_layers": int(num_layers), "config_sha256": config_sha256,
            "device_type": device_type, "quantizer": QUANTIZER, "code_sha256": _solver_code_sha256(),
            "wt_eval_sha256": meta["wt_eval_sha256"], "code_eval_sha256": meta["code_eval_sha256"]}


def refuse_mismatched_resume_pins(saved: dict | None, expected: dict) -> None:
    """Raise ``ValueError`` naming every pin where the resume file and this run disagree."""
    if saved == expected:
        return
    saved = saved or {}
    differ = sorted({k for k in expected if saved.get(k) != expected[k]} | (set(saved) - set(expected)))
    raise ValueError("resume file pins differ from this run: "
                     + "; ".join(f"{k}: saved {saved.get(k)!r}, now {expected.get(k)!r}" for k in differ)
                     + " (a missing pin means the file predates it); start a new stage dir")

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
def _had_f32(block: int, device: str) -> torch.Tensor:
    return make_hadamard(block, device, torch.float32)


def unrot_noperm_f32(Xr: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Inverse of ``rotate_had_noperm`` (the block matrix is symmetric and orthonormal, the signs are +-1)."""
    block = had_block_for_k(Xr.shape[-1])
    return ((Xr.float().reshape(-1, block) @ _had_f32(block, str(Xr.device))).reshape(Xr.shape)) * signs.float()


def blk32_paired_ci_windowed(arr_a, arr_b, n_boot=10000, seed=20261125, win_len=SEQ_LEN - 1):
    """Paired 32-token block bootstrap over ``n`` windows of ``win_len`` predicted tokens."""
    if win_len < 1 or win_len > SEQ_LEN - 1:
        raise ValueError(f"invalid bootstrap win_len {win_len}")
    n_win, rem = divmod(len(arr_a), win_len)
    if rem or n_win < 1 or len(arr_b) != len(arr_a):
        raise ValueError(f"per-token arrays of {len(arr_a)} and {len(arr_b)} are not whole windows of {win_len}")
    diff = (np.asarray(arr_a, dtype=np.float64) - np.asarray(arr_b, dtype=np.float64)).reshape(n_win, win_len)
    point = float(diff.mean())
    full, tail = divmod(win_len, 32)
    lens = [32] * full + ([tail] if tail else [])
    n_blocks = len(lens)
    block_sums = np.zeros((n_win, n_blocks), dtype=np.float64)
    pos = 0
    for bi, ln in enumerate(lens):
        block_sums[:, bi] = diff[:, pos : pos + ln].sum(axis=1)
        pos += ln
    if pos != win_len:
        raise ValueError(f"bootstrap blocks cover {pos} positions, expected {win_len}")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_blocks, size=(n_boot, n_win, n_blocks))
    flat = block_sums.reshape(-1)[np.arange(n_win)[None, :, None] * n_blocks + idx]
    boots = flat.sum(axis=2).mean(axis=1) / float(win_len)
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
    if pname in ("mlp.gate_proj", "mlp.up_proj", "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"):
        return "mlp_in"
    if pname in ("mlp.down_proj", "mlp.shared_expert.down_proj"):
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


# model_type -> (config class, model class, mrope).  A nested ``text_config`` (conditional-generation checkpoint)
# keeps its text weights under ``model.language_model.``, a flat causal-LM config under ``model.``.
_ARCHS = {
    "qwen3_5_text": ("Qwen3_5TextConfig", "Qwen3_5TextModel", True),
    "qwen3_5_moe_text": ("Qwen3_5MoeTextConfig", "Qwen3_5MoeTextModel", True),
    "gemma4_text": ("Gemma4TextConfig", "Gemma4TextModel", False),
    "llama": ("LlamaConfig", "LlamaModel", False),
    "olmoe": ("OlmoeConfig", "OlmoeModel", False),
    "qwen3_moe": ("Qwen3MoeConfig", "Qwen3MoeModel", False),
}


def load_arch(cfg_raw: dict):
    """(config class, model class, text config dict, weight prefix, mrope) per supported family."""
    import transformers

    text = cfg_raw.get("text_config")
    nested = isinstance(text, dict)
    text = text if nested else cfg_raw
    model_type = text.get("model_type")
    if model_type not in _ARCHS:
        raise SystemExit(f"unsupported model_type {model_type!r}: add an adapter to load_arch()")
    cfg_name, model_name, mrope = _ARCHS[model_type]
    if not (hasattr(transformers, cfg_name) and hasattr(transformers, model_name)):
        raise SystemExit(f"model_type {model_type!r} needs transformers.{model_name}, which this transformers lacks")
    return (getattr(transformers, cfg_name), getattr(transformers, model_name), text,
            "model.language_model." if nested else "model.", mrope)


@torch.no_grad()
def solve_projection(w_src: torch.Tensor, w_dev: torch.Tensor, solver: "GroupSolver | None", signs: torch.Tensor,
                     dev, label: str, rtn_mode: str | None = None) -> dict:
    """One projection: the RTN control tensors, then the guarded GPTQ solution (or RTN when ``solver`` is None).

    ``w_src`` is the source weight (the RTN input, any device and dtype), ``w_dev`` the weight the layer runs
    with, on ``dev``.  ``solver=None`` writes the RTN tensors and labels them ``rtn_mode``.  Returns the packed
    tensors, ``mode``/``diag``, the weight SQNR of the written tensors and the three decoded forms the closed
    loop needs: ``deq`` (GPTQ, original basis, BF16), ``wi8_t`` (int8 ``[K, N]``) and ``rtn_deq``.
    """
    rp = quantize_pack_hf_int4(w_src, seed=HAD_SEED, device=dev)
    wi8_r = unpack_hf_int4_fast(rp["q_pack"].to(dev), rp["u_pack"].to(dev))
    q_rtn = wi8_r.float() * rp["d_row"].to(dev)[:, None]
    rtn_deq = unrot_noperm_f32(q_rtn, signs).to(torch.bfloat16)
    del wi8_r

    w_rot = rotate_had_noperm(w_dev.detach().float(), signs)
    if solver is None:
        if rtn_mode is None:
            raise ValueError(f"{label}: a projection without a solver needs an RTN mode label")
        sq = _finite_or_none(weight_sqnr_db(w_rot, q_rtn), 3)
        sol = {"q_rot": q_rtn, "q_pack": rp["q_pack"], "u_pack": rp["u_pack"], "d_row": rp["d_row"].to(dev),
               "mode": rtn_mode,
               "diag": {"solver_mode": rtn_mode, "rtn_w_sqnr_db": sq, "final_w_sqnr_db": sq,
                        "final_loss_ratio_vs_rtn": 1.0, "attempts": []}}
    else:
        _, _, d_rtn = _q_u_from_logical(w_rot)
        sol = solver.solve(w_rot, d_rtn, q_rtn, rp, label=label)
    Q_rot, q_pack, u_pack, d_sel = sol["q_rot"], sol["q_pack"], sol["u_pack"], sol["d_row"]
    del rp, q_rtn
    wi8 = unpack_hf_int4_fast(q_pack.to(dev), u_pack.to(dev))
    Q_rt = wi8.float() * d_sel[:, None]
    rt_diff = float((Q_rot - Q_rt).abs().max().item())
    if rt_diff != 0.0:
        raise ValueError(f"{label} pack roundtrip diff {rt_diff}")
    sqnr = round(10.0 * math.log10(
        float(w_rot.pow(2).sum().item()) / max(float((w_rot - Q_rt).pow(2).sum().item()), 1e-30)), 3)
    return {"q_pack": q_pack, "u_pack": u_pack, "d_row": d_sel, "mode": sol["mode"], "diag": sol["diag"],
            "w_sqnr": sqnr, "deq": unrot_noperm_f32(Q_rt, signs).to(torch.bfloat16),
            "wi8_t": wi8.t().contiguous(), "rtn_deq": rtn_deq}


def record_packed(save: dict, meta: dict, prefix: str, names: dict, res: dict, src_sha: str, k: int) -> None:
    """Add one solved projection to a layer file: tensors under ``names`` (role -> suffix) and its metadata."""
    for role in ("q_pack", "u_pack", "d_row"):
        value = res[role].detach().cpu().contiguous()
        save[f"{prefix}.{names[role]}"] = value.float().contiguous() if role == "d_row" else value
    meta[prefix + ".src_sha256"] = src_sha
    meta[prefix + ".packed_sha256"] = packed_sha256(*(save[f"{prefix}.{names[r]}"] for r in ("q_pack", "u_pack", "d_row")))
    meta[prefix + ".had_block"] = str(had_block_for_k(k))
    meta[prefix + ".solver_mode"] = res["mode"]


DENSE_NAMES = {"q_pack": "q_pack", "u_pack": "u_pack", "d_row": "d_row"}


def solve_expert_bank(module, source, cap: ExpertHessians, fused_cpu: dict, min_tokens: int, signs_in, signs_down,
                      dev, label: str, save: dict, meta: dict) -> tuple[dict, dict]:
    """Solve every expert of one bank.  Returns ``(log summary, closed-loop arms)``.

    An expert with fewer than ``min_tokens`` routed tokens is written as RTN (``COLD_EXPERT_MODE``); every other
    expert goes through ``GroupSolver`` with the ``mlp_in`` damping for ``gate``/``up`` and ``mlp_down`` for
    ``down``.  An expert's Hessians are dropped as soon as it is solved.
    """
    n_exp, inter = source.num_experts, source.intermediate_size
    arms = {"gptq_gu": torch.empty_like(module.gate_up_proj.data), "gptq_dn": torch.empty_like(module.down_proj.data),
            "rtn_gu": torch.empty_like(module.gate_up_proj.data), "rtn_dn": torch.empty_like(module.down_proj.data),
            "tables": []}
    modes: dict[str, int] = {}
    nondefault: dict[str, dict] = {}
    sqnrs, cold = [], []
    for e in range(n_exp):
        is_cold = cap.counts[e] < min_tokens
        solver_in = solver_dn = None
        if is_cold:
            cold.append(e)
            cap.drop(e)
        else:
            h_in, h_dn = cap.take(e)
            solver_in = GroupSolver(h_in, DAMP_BY_GROUP["mlp_in"], dev)
            solver_dn = GroupSolver(h_dn, DAMP_BY_GROUP["mlp_down"], dev)
            del h_in, h_dn
        gate_up_src = fused_cpu["gate_up_proj"][e]
        jobs = {"gate_proj": (gate_up_src[:inter], module.gate_up_proj[e, :inter], solver_in, signs_in),
                "up_proj": (gate_up_src[inter:], module.gate_up_proj[e, inter:], solver_in, signs_in),
                "down_proj": (fused_cpu["down_proj"][e], module.down_proj[e], solver_dn, signs_down)}
        table = {}
        for proj, (w_src, w_dev, solver, signs) in jobs.items():
            w_src = w_src.contiguous()
            res = solve_projection(w_src, w_dev, solver, signs, dev, f"{label}.e{e}.{proj}", COLD_EXPERT_MODE)
            prefix = f"{source.namespace}.{e}.{proj}"
            record_packed(save, meta, prefix, EXPERT_TENSOR_SUFFIXES, res, tensor_sha256(w_src), w_dev.shape[1])
            meta[prefix + ".routed_tokens"] = str(cap.counts[e])
            if proj == "down_proj":
                arms["gptq_dn"][e], arms["rtn_dn"][e] = res["deq"], res["rtn_deq"]
            else:
                rows = slice(0, inter) if proj == "gate_proj" else slice(inter, 2 * inter)
                arms["gptq_gu"][e, rows], arms["rtn_gu"][e, rows] = res["deq"], res["rtn_deq"]
            table[proj.removesuffix("_proj")] = (res["wi8_t"], res["d_row"])
            modes[res["mode"]] = modes.get(res["mode"], 0) + 1
            sqnrs.append(res["w_sqnr"])
            if res["mode"] not in ("gptq_default", COLD_EXPERT_MODE):
                nondefault[f"{e}.{proj}"] = res["diag"]
            del res
        arms["tables"].append(table)
        for solver in (solver_in, solver_dn):
            if solver is not None:
                solver.close()
        del solver_in, solver_dn, table
    counts = cap.counts
    summary = {"num_experts": n_exp, "min_expert_tokens": min_tokens, "routed_tokens_min": min(counts),
               "routed_tokens_max": max(counts), "experts_without_tokens": sum(c == 0 for c in counts),
               "cold_experts": cold, "solver_modes": modes, "w_sqnr_db_mean": round(float(np.mean(sqnrs)), 3),
               "nondefault": nondefault}
    return summary, arms


def check_packed_coverage(layer_dir: Path, plan: dict, quant_sources: list) -> int:
    """Raise ``ValueError`` unless the layer files hold exactly the projections the converter will quantize."""
    expected = {k[: -len(".weight")] for k in plan["keys"]}
    for src in quant_sources:
        expected |= {f"{src.namespace}.{e}.{proj}" for e in range(src.num_experts) for proj in EXPERT_PROJECTIONS}
    found: set[str] = set()
    for path in sorted(layer_dir.glob("*.safetensors")):
        with safe_open(str(path), framework="pt", device="cpu") as f:
            found |= {k[: -len(".src_sha256")] for k in (f.metadata() or {}) if k.endswith(".src_sha256")}
    if found != expected:
        raise ValueError(f"layer files cover {len(found)} projections but the converter will quantize {len(expected)}; "
                         f"missing {sorted(expected - found)[:4]}, unexpected {sorted(found - expected)[:4]}")
    return len(found)


def tokenizer_row_prefix(model_dir: str) -> list[int] | None:
    """The row prefix the model's tokenizer requires (``gptq_corpus.row_prefix``), or None without tokenizer files."""
    if not Path(model_dir, "tokenizer_config.json").exists():
        return None
    from transformers import AutoTokenizer

    return gptq_corpus.row_prefix(AutoTokenizer.from_pretrained(model_dir))


def check_row_prefix(prefix: list[int], row_sets: dict[str, list]) -> None:
    """Refuse calibration or eval rows that do not start with the tokenizer's BOS prefix.

    A Gemma corpus built without BOS calibrates and scores the model out of distribution
    (BF16 WikiText-2 perplexity in the hundreds), so its KL and perplexity numbers mean nothing.
    """
    n = len(prefix)
    missing = {name: sum(1 for r in rows if [int(x) for x in r[:n]] != prefix) for name, rows in row_sets.items()}
    missing = {name: k for name, k in missing.items() if k}
    if missing:
        raise ValueError(f"rows without the tokenizer's BOS prefix {prefix}: {missing}; "
                         "rebuild the corpus and chat eval file with build_gptq_corpus.py from v0.4.1 or later")


def resolve_eval_starts(meta: dict, cal_rows: list, eval_rows: dict[str, list],
                        bos_prefix: list[int] | None) -> dict[str, int]:
    """First scored target position per eval domain; fail closed on chat-wrapped corpus metadata."""
    if meta.get("chat_template_wrapped"):
        rp = meta.get("row_prefix_ids")
        es = meta.get("eval_start_pos")
        if not isinstance(rp, list) or not rp or not all(isinstance(x, int) and not isinstance(x, bool) for x in rp):
            raise ValueError("chat_template_wrapped corpus needs a non-empty integer list meta.row_prefix_ids")
        if not isinstance(es, int) or isinstance(es, bool) or es != len(rp) or not (1 <= es < SEQ_LEN):
            raise ValueError(f"chat_template_wrapped corpus has invalid meta.eval_start_pos={es!r} for prefix len {len(rp)}")
        if bos_prefix and rp[: len(bos_prefix)] != bos_prefix:
            raise ValueError(f"chat_template_wrapped row_prefix_ids {rp[:len(bos_prefix)]} does not start with BOS {bos_prefix}")
        bad = {name: sum(1 for r in rows if [int(x) for x in r[:es]] != rp)
               for name, rows in (("cal", cal_rows), ("wt2", eval_rows["wt2"]), ("code", eval_rows["code"]))}
        bad = {k: v for k, v in bad.items() if v}
        if bad:
            raise ValueError(f"chat_template_wrapped rows missing meta.row_prefix_ids: {bad}")
        return {dom: (1 if dom == "ood_chat" else es) for dom in eval_rows}
    if "eval_start_pos" in meta and meta["eval_start_pos"] != 1:
        raise ValueError(f"non-chat corpus has unexpected meta.eval_start_pos={meta['eval_start_pos']!r}")
    return {dom: 1 for dom in eval_rows}


def read_eval_rows(corpus: dict, meta: dict, chat_eval: str | None) -> tuple[dict[str, list], dict]:
    """Eval rows by domain, checked against their digests: wt2 and code from the corpus, ood_chat from ``chat_eval``.

    ``chat_eval`` is a ``torch.save`` file ``{"ood_chat_eval_rows": [[token ids] x n], "meta": {"ood_chat_eval_sha256":
    ...}}`` (``build_gptq_corpus.py --chat-prompts``).  Its rows must share no 6-gram with the calibration rows;
    that is recomputed here, not taken from the file.  Returns ``(rows by domain, chat file description)``.
    """
    names = {"wt2": "wt_eval", "code": "code_eval"}
    rows = {"wt2": corpus["wt_eval_rows"], "code": corpus["code_eval_rows"]}
    for dom, r in rows.items():
        if sha256_ids(r) != meta[f"{names[dom]}_sha256"]:
            raise ValueError(f"corpus {names[dom]} rows do not match meta {names[dom]}_sha256: tampered or mixed corpus file")
    chat_info: dict = {}
    if chat_eval is not None:
        payload = torch.load(chat_eval, map_location="cpu", weights_only=True)
        if "ood_chat_eval_rows" not in payload or "ood_chat_eval_sha256" not in payload.get("meta", {}):
            raise ValueError(f"{chat_eval}: need ood_chat_eval_rows and meta.ood_chat_eval_sha256")
        chat = payload["ood_chat_eval_rows"]
        if sha256_ids(chat) != payload["meta"]["ood_chat_eval_sha256"]:
            raise ValueError(f"{chat_eval}: rows do not match meta ood_chat_eval_sha256: tampered chat eval file")
        cal_start = int(meta.get("eval_start_pos", 0)) if meta.get("chat_template_wrapped") else 0
        cal_for_overlap = [r[cal_start:] for r in corpus["cal_rows"]] if cal_start else corpus["cal_rows"]
        shared = gptq_corpus.ngrams(chat) & gptq_corpus.ngrams(cal_for_overlap)
        if shared:
            raise ValueError(f"{chat_eval}: the chat eval rows share {len(shared)} 6-grams with the calibration rows")
        rows["ood_chat"] = chat
        chat_info = {"file": Path(chat_eval).name, "n_rows": len(chat), "ood_chat_eval_sha256": payload["meta"]["ood_chat_eval_sha256"],
                     "chat_template_sha256": payload["meta"].get("chat_template_sha256")}
    for dom, r in rows.items():
        if not r or any(len(x) != SEQ_LEN for x in r):
            raise ValueError(f"the {dom} eval set must be rows of {SEQ_LEN} tokens")
    return rows, chat_info


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bf16-dir", required=True, help="source checkpoint: config.json, index and BF16 safetensors")
    ap.add_argument("--stage-dir", required=True, help="output folder (layer files, KL json, resume file)")
    ap.add_argument("--corpus", required=True, help="corpus.pt written by build_gptq_corpus.py")
    ap.add_argument("--device", default="xpu:0", help="xpu:0 for a real run, cpu for a tiny model")
    ap.add_argument("--min-expert-tokens", type=parse_min_expert_tokens, default=MIN_EXPERT_TOKENS_AUTO,
                    metavar="auto|N",
                    help="a routed expert with fewer calibration tokens is written as RTN (rtn_cold_expert); "
                         "auto = max(64, expert hidden size), e.g. 2816 for Gemma-4")
    ap.add_argument("--chat-eval", default=None, metavar="FILE",
                    help="chat-templated eval rows (build_gptq_corpus.py --chat-prompts): also score KL on them (domain ood_chat)")
    ap.add_argument("--skip-patterns", default=DEFAULT_SKIP,
                    help="comma list; matching tensors stay BF16.  Must equal the converter's --skip-patterns")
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
    cal_rows = corpus["cal_rows"]
    meta = corpus["meta"]
    eval_rows, chat_info = read_eval_rows(corpus, meta, args.chat_eval)
    domains = list(eval_rows)
    if sha256_ids(cal_rows) != meta["cal_sha256"]:
        raise ValueError("corpus cal rows do not match meta cal_sha256: tampered or mixed corpus file")
    if meta["overlap_wt2_eval_6gram"] != 0 or meta["overlap_code_eval_6gram"] != 0:
        raise ValueError("corpus meta reports 6-gram overlap between calibration and evaluation text")
    prefix = tokenizer_row_prefix(BF16_DIR)
    if prefix is not None:
        check_row_prefix(prefix, {"cal": cal_rows, **eval_rows})
    eval_start_by_dom = resolve_eval_starts(meta, cal_rows, eval_rows, prefix)

    BF = ShardReader(BF16_DIR, max_open=2)
    config_bytes = Path(BF16_DIR, "config.json").read_bytes()
    cfg_raw = json.loads(config_bytes)
    Cfg, Model, text_cfg, P, mrope = load_arch(cfg_raw)
    full_cfg = Cfg(**text_cfg)
    full_cfg._attn_implementation = "sdpa"
    num_layers = int(full_cfg.num_hidden_layers)
    layer_types = list(getattr(full_cfg, "layer_types", None) or ["full_attention"] * num_layers)
    if len(layer_types) < num_layers or set(layer_types) - KNOWN_LAYER_TYPES:
        raise ValueError(f"unsupported layer_types {sorted(set(layer_types) - KNOWN_LAYER_TYPES)}")
    if getattr(full_cfg, "hidden_size_per_layer_input", 0):
        raise ValueError("per-layer input embeddings are not supported")
    if getattr(full_cfg, "num_kv_shared_layers", 0):
        raise ValueError("layers that share another layer's KV states are not supported")

    # What the converter will quantize: dense linears by eligibility, routed-expert banks unless opted out.
    patterns = [p.strip() for p in args.skip_patterns.split(",") if p.strip()]
    plan = dry_run_layer_mapping(BF16_DIR, args.skip_patterns)
    format_version = FORMAT_VERSION_V2 if (plan["expert_namespaces"] or plan["had64_linears"]) else FORMAT_VERSION
    _, meta_for, shard_handles = metadata_reader(Path(BF16_DIR), BF.wmap)
    try:
        all_sources = scan_experts(sorted(BF.wmap), meta_for, cfg_raw)
        quant_sources = scan_experts(sorted(BF.wmap), meta_for, cfg_raw, skipped=lambda name: should_skip(name, patterns))
        require_packable(quant_sources)
    finally:
        shard_handles.clear()
    min_tokens = resolve_min_expert_tokens(args.min_expert_tokens, max((s.hidden_size for s in quant_sources), default=0))
    arms = list(ARMS) + (["V2_GPTQ_AUTO"] if quant_sources else [])
    body_arms = [a for a in arms if a != "BF16_reference"]
    run_pins: dict = {}
    if quant_sources:
        run_pins["min_expert_tokens"] = min_tokens
    if chat_info:
        run_pins["eval_domains"], run_pins["chat_eval_sha256"] = domains, chat_info["ood_chat_eval_sha256"]
    if meta.get("chat_template_wrapped"):
        run_pins["chat_template_wrapped"] = True
        run_pins["eval_start_pos"] = eval_start_by_dom["wt2"]
    if args.skip_patterns != DEFAULT_SKIP:
        run_pins["skip_patterns"] = args.skip_patterns
    run_pins = run_pins or None
    pins = resume_pins(architectures=cfg_raw.get("architectures"), num_layers=num_layers,
                       config_sha256=hashlib.sha256(config_bytes).hexdigest(), device_type=DEV.type, meta=meta)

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
    create_sliding_mask = getattr(qmod, "create_sliding_window_causal_mask", None)
    rotary_emb = build_rotary_emb(type(shell.rotary_emb), full_cfg, DEV)
    rope_by_layer_type = "layer_type" in inspect.signature(rotary_emb.forward).parameters  # Gemma: local/global RoPE
    # Gemma-family embeddings are scaled by sqrt(H), rounded in the weight dtype.
    embed_scale = embed_scale_of(getattr(shell, "embed_tokens", None))
    logit_cap = getattr(full_cfg, "final_logit_softcapping", None)
    norm_mod = type(shell.norm)(full_cfg.hidden_size, eps=full_cfg.rms_norm_eps)
    norm_mod.load_state_dict({"weight": BF.get(P + "norm.weight")})
    norm_mod = norm_mod.to(device=DEV, dtype=torch.bfloat16).eval()
    del shell
    head_key = P + "embed_tokens.weight" if getattr(full_cfg, "tie_word_embeddings", False) else "lm_head.weight"

    def embed(ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        out = F.embedding(ids, weight)
        return out if embed_scale is None else out * torch.tensor(embed_scale, device=out.device).to(out.dtype)

    def make_ctx(B: int):
        dummy = torch.empty((B, SEQ_LEN, full_cfg.hidden_size), device=DEV, dtype=torch.bfloat16)
        if mrope:  # Qwen3.5: text positions plus three rotary sections
            pos4 = torch.arange(SEQ_LEN, device=DEV).view(1, 1, -1).expand(4, B, -1)
            tp, pe = pos4[0], rotary_emb(dummy, pos4[1:])
        else:
            tp = torch.arange(SEQ_LEN, device=DEV).view(1, -1).expand(B, -1)
            pe = ({lt: rotary_emb(dummy, tp, lt) for lt in sorted(set(layer_types))} if rope_by_layer_type
                  else rotary_emb(dummy, tp))
        mk = {"config": full_cfg, "inputs_embeds": dummy, "attention_mask": None, "past_key_values": None, "position_ids": tp}
        masks = {"full_attention": create_causal_mask(**mk)}
        if create_recurrent_attention_mask is not None:
            masks["linear_attention"] = create_recurrent_attention_mask(**mk)
        if "sliding_attention" in layer_types:
            if create_sliding_mask is None:
                raise ValueError("this model has sliding_attention layers but transformers has no sliding-window mask")
            masks["sliding_attention"] = create_sliding_mask(**mk)
        del dummy
        return tp, pe, masks

    ctx_cache = {}

    def ctx_for(n_rows: int):
        if n_rows not in ctx_cache:
            ctx_cache[n_rows] = make_ctx(n_rows)
        return ctx_cache[n_rows]

    ctx_mb = ctx_for(MB_SEQS)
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
        if ck.get("run") != run_pins:
            raise ValueError(f"resume file was written with run settings {ck.get('run')!r} (None = defaults), this run "
                             f"uses {run_pins!r}; start a new stage dir")
        refuse_mismatched_resume_pins(ck.get("pins"), pins)
        start_layer = int(ck["next_layer"])
        h_cal_cpu = ck["h_cal_cpu"]
        bf16_states = {d: ck["bf16_states"][d].to(DEV) for d in domains}
        states = {a: {d: ck["states"][a][d].to(DEV) for d in domains} for a in body_arms}
        layer_logs = ck["layer_logs"]
        quantized_count = int(ck["quantized_count"])
        quantized_expert_count = int(ck.get("quantized_expert_count", 0))
        del ck
        gc.collect()
    else:
        start_layer = 0
        with torch.no_grad():
            emb_w = BF.get(P + "embed_tokens.weight").to(device=DEV, dtype=torch.bfloat16)
            bf16_states = {d: embed(torch.tensor(eval_rows[d], dtype=torch.long, device=DEV), emb_w) for d in domains}
            cal_ids = torch.tensor(cal_rows, dtype=torch.long)
            states = {a: {d: bf16_states[d].clone() for d in domains} for a in body_arms}
            h_cal_cpu = torch.empty((n_cal, SEQ_LEN, full_cfg.hidden_size), dtype=torch.bfloat16, device="cpu")
            for s0 in range(0, n_cal, 32):
                s1 = min(s0 + 32, n_cal)
                h_cal_cpu[s0:s1] = embed(cal_ids[s0:s1].to(DEV), emb_w).cpu()
            del emb_w, cal_ids
            _empty_cache(DEV)
        layer_logs = {}
        quantized_count = quantized_expert_count = 0

    peak_hessian_gib = max((expert_hessian_gib(s.num_experts, s.hidden_size, s.intermediate_size)
                            for s in quant_sources), default=0.0)
    for lidx in range(start_layer, num_layers):
        tl0 = time.perf_counter()
        with torch.device("meta"):
            layer = LayerCls(full_cfg, lidx)
        layer = layer.to_empty(device="cpu")
        prefix = f"{P}layers.{lidx}."
        layer_sources = {f"{s.namespace}.{name}": (s, name) for s in all_sources if s.namespace.startswith(prefix)
                         for name in ("gate_up_proj", "down_proj")}

        def read_src(key, index=None):
            tensor = BF.get(key)
            return tensor if index is None else tensor[index]

        def load_state(pname):
            key = prefix + pname
            if key not in BF.wmap and key in layer_sources:  # fused or per-expert bank, whatever the disk layout
                source, fused_name = layer_sources[key]
                return source.read_fused(read_src, fused_name)
            return BF.get(key)

        sd = {pname: load_state(pname) for pname in layer.state_dict().keys()}
        layer.load_state_dict(sd, strict=True)
        layer = layer.to(device=DEV, dtype=torch.bfloat16).eval()
        ltype = layer_types[lidx]
        # Quantized linears: what the converter would pick (not a router, not opted out, K on the Hadamard grid).
        linears = [(n, m) for n, m in layer.named_modules() if isinstance(m, nn.Linear)
                   and decoder_linear_eligibility(f"{prefix}{n}.weight", tuple(m.weight.shape), sd[n + ".weight"].dtype,
                                                  patterns)[0]]
        src_sha = {n: tensor_sha256(sd[n + ".weight"]) for n, _ in linears}
        src_cpu = {n: sd[n + ".weight"] for n, _ in linears}
        banks = []
        for source in quant_sources:
            if not source.namespace.startswith(prefix):
                continue
            rel = source.namespace[len(prefix):]
            module = layer.get_submodule(rel)
            if not is_experts_module(module):
                raise ValueError(f"{source.namespace}: the layer has no fused routed-experts module at {rel!r}")
            fused_cpu = {name: sd[f"{rel}.{name}"] for name in ("gate_up_proj", "down_proj")}
            banks.append((rel, module, source, fused_cpu))
        del sd
        accepts_kv = "shared_kv_states" in inspect.signature(layer.forward).parameters

        def run_layer(h_in, ctx):
            tp, pe, masks = ctx
            kwargs = {"position_embeddings": pe[ltype] if isinstance(pe, dict) else pe, "attention_mask": masks[ltype],
                      "position_ids": tp, "past_key_values": None, "use_cache": False}
            if accepts_kv:
                kwargs["shared_kv_states"] = {}
            out = layer(h_in, **kwargs)
            return out[0] if isinstance(out, tuple) else out

        # 1) BF16 reference eval stream
        with torch.no_grad():
            for dom in domains:
                bf16_states[dom] = run_layer(bf16_states[dom], ctx_for(len(eval_rows[dom])))

        orig_fwd = {n: m.forward for n, m in linears}
        mods = dict(linears)
        group_to_projs = {}
        group_rep = {}
        for n, m in linears:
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
                    x = inp[0].detach()
                    if x.ndim == 2:  # a shared expert reads the flattened [B*S, K] tokens
                        if x.shape[0] % SEQ_LEN:
                            raise RuntimeError(f"a flattened input of {x.shape[0]} tokens is not a multiple of {SEQ_LEN}; "
                                               "cannot exclude position zero")
                        x = x.reshape(-1, SEQ_LEN, k)
                    x = x[:, 1:, :].reshape(-1, k).float()
                    xr = rotate_had_noperm(x, get_signs(k))
                    H_gpu[gn].addmm_(xr.T, xr)
                    tok_cnt[gn] += int(xr.shape[0])
                return _h
            hooks.append(mods[rep_n].register_forward_pre_hook(_mk_hook(g, mods[rep_n].in_features)))
        caps = {}
        for rel, module, source, _ in banks:
            caps[rel] = ExpertHessians(module, SEQ_LEN, get_signs(source.hidden_size), get_signs(source.intermediate_size), DEV)
            hooks.append(module.register_forward_pre_hook(caps[rel], with_kwargs=True))

        with torch.no_grad():
            for mb in range(1, n_cal // MB_SEQS + 1):
                s0, s1 = (mb - 1) * MB_SEQS, mb * MB_SEQS
                _ = run_layer(h_cal_cpu[s0:s1].to(DEV), ctx_mb)
                if mb % 8 == 0:
                    for g in H_gpu:
                        H_cpu[g].add_(H_gpu[g].cpu().double())
                        H_gpu[g].zero_()
                    for cap in caps.values():
                        cap.flush()
        for g in H_gpu:
            H_cpu[g].add_(H_gpu[g].cpu().double())
        for cap in caps.values():
            cap.flush()
            cap.release_device()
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
                    res = solve_projection(src_cpu[pname], mods[pname].weight, solver, get_signs(k), DEV,
                                           f"L{lidx}.{pname}")
                    layer_w_sqnr[pname] = res["w_sqnr"]
                    layer_stability[pname] = res["diag"]
                    gptq_w_bf16[pname], rtn_w_bf16[pname] = res["deq"], res["rtn_deq"]
                    gptq_wi8_t[pname], gptq_drow[pname] = res["wi8_t"], res["d_row"]
                    record_packed(layer_save_tensors, layer_meta, prefix + pname, DENSE_NAMES, res, src_sha[pname], k)
                    quantized_count += 1
                    del res

            solver.close()
            del solver, H_mean
            _empty_cache(DEV)
        del src_cpu

        expert_logs, expert_arms = {}, {}
        for rel, module, source, fused_cpu in banks:
            cap = caps[rel]
            print(f"[L{lidx}] experts {rel}: E={source.num_experts} routed tokens min/max "
                  f"{min(cap.counts)}/{max(cap.counts)}, cold(<{min_tokens})="
                  f"{sum(c < min_tokens for c in cap.counts)}", flush=True)
            with torch.no_grad():
                expert_logs[rel], expert_arms[rel] = solve_expert_bank(
                    module, source, cap, fused_cpu, min_tokens, get_signs(source.hidden_size),
                    get_signs(source.intermediate_size), DEV, f"L{lidx}.{rel}", layer_save_tensors, layer_meta)
            quantized_expert_count += source.num_experts * len(EXPERT_PROJECTIONS)
        del caps

        st_path = LAYER_OUT_DIR / f"layer_{lidx:03d}.safetensors"
        st_tmp = LAYER_OUT_DIR / f"layer_{lidx:03d}.safetensors.tmp"
        save_safetensors(layer_save_tensors, str(st_tmp),
                         metadata={"quantizer": QUANTIZER, "had_seed": str(HAD_SEED),
                                   "format_version": format_version, **layer_meta})
        os.replace(st_tmp, st_path)
        del layer_save_tensors

        # 4) Closed-loop update of h_cal_cpu through the quantized (W4A16) layer, then the eval arms
        orig_experts = {rel: (module.forward, module.gate_up_proj.data, module.down_proj.data)
                        for rel, module, _, _ in banks}

        def use_expert_weights(arm: str):
            for rel, module, _, _ in banks:
                module.forward = orig_experts[rel][0]
                module.gate_up_proj.data = expert_arms[rel][f"{arm}_gu"]
                module.down_proj.data = expert_arms[rel][f"{arm}_dn"]

        with torch.no_grad():
            for n, m in linears:
                set_w4a16_forward(m, gptq_w_bf16[n], None)
            use_expert_weights("gptq")
            for s0 in range(0, n_cal, MB_SEQS):
                s1 = s0 + MB_SEQS
                hb = run_layer(h_cal_cpu[s0:s1].to(DEV), ctx_mb)
                h_cal_cpu[s0:s1] = hb.cpu()
                del hb
            for dom in domains:
                states["V2_GPTQ_W4A16"][dom] = run_layer(states["V2_GPTQ_W4A16"][dom], ctx_for(len(eval_rows[dom])))
            for n, m in linears:
                set_w4a8_forward(m, gptq_wi8_t[n], gptq_drow[n], get_signs(m.in_features), None)
            if "V2_GPTQ_AUTO" in body_arms:
                # Matches live HF_INT4_G16_MODE=auto on MoE: dense linears W4A8, routed experts W4A16.
                for dom in domains:
                    states["V2_GPTQ_AUTO"][dom] = run_layer(states["V2_GPTQ_AUTO"][dom], ctx_for(len(eval_rows[dom])))
            for rel, module, source, _ in banks:
                module.forward = w4a8_experts_forward(module, expert_arms[rel]["tables"], get_signs(source.hidden_size),
                                                      get_signs(source.intermediate_size), live_w4a8_gemm)
            for dom in domains:
                states["V2_GPTQ_W4A8"][dom] = run_layer(states["V2_GPTQ_W4A8"][dom], ctx_for(len(eval_rows[dom])))
            for n, m in linears:
                set_w4a16_forward(m, rtn_w_bf16[n], None)
            use_expert_weights("rtn")
            for dom in domains:
                states["RTN_W4A16"][dom] = run_layer(states["RTN_W4A16"][dom], ctx_for(len(eval_rows[dom])))
            for n, m in linears:
                m.forward = orig_fwd[n]
            for rel, module, _, _ in banks:
                module.forward, module.gate_up_proj.data, module.down_proj.data = orig_experts[rel]
            del gptq_w_bf16, gptq_wi8_t, gptq_drow, rtn_w_bf16, expert_arms, orig_experts

        dt = round(time.perf_counter() - tl0, 2)
        layer_logs[f"L{lidx:03d}"] = {"wall_s": dt, "type": ltype, "n_linears": len(linears), "w_sqnr_db": layer_w_sqnr,
                                       "stability": layer_stability}
        if expert_logs:
            layer_logs[f"L{lidx:03d}"]["experts"] = expert_logs
        cold_note = f" cold_experts={sum(len(b['cold_experts']) for b in expert_logs.values())}" if expert_logs else ""
        print(f"[L{lidx+1:02d}/{num_layers}] {dt:6.1f}s ({ltype:16s}) down_wSQNR={layer_w_sqnr.get('mlp.down_proj', float('nan')):5.2f} "
              f"guard_nondefault={sum(v['solver_mode'] != 'gptq_default' for v in layer_stability.values())}{cold_note} "
              f"RSS={peak_rss_gib():5.2f}GiB elapsed={time.perf_counter()-t0_all:7.1f}s", flush=True)

        del layer, linears, orig_fwd, mods, H_cpu, banks
        gc.collect()
        _empty_cache(DEV)

        if (lidx + 1) % 4 == 0 or (lidx + 1) == num_layers:
            tmp_ck = str(RESUME_PT) + ".tmp"
            torch.save({
                "next_layer": lidx + 1,
                "cal_sha256": meta["cal_sha256"],
                "guard": guard_config(),
                "run": run_pins,
                "pins": pins,
                "h_cal_cpu": h_cal_cpu,
                "bf16_states": {d: bf16_states[d].cpu() for d in domains},
                "states": {a: {d: states[a][d].cpu() for d in domains} for a in body_arms},
                "layer_logs": layer_logs,
                "quantized_count": quantized_count,
                "quantized_expert_count": quantized_expert_count,
            }, tmp_ck)
            os.replace(tmp_ck, RESUME_PT)

    expected = sum(v["n_linears"] for v in layer_logs.values())
    expected_experts = sum(b["num_experts"] * len(EXPERT_PROJECTIONS)
                           for v in layer_logs.values() for b in v.get("experts", {}).values())
    if (len(layer_logs) != num_layers or quantized_count != expected or quantized_expert_count != expected_experts):
        raise ValueError(f"layer count {len(layer_logs)} (want {num_layers}), module count {quantized_count} "
                         f"(want {expected}) or expert matrix count {quantized_expert_count} (want {expected_experts}) is wrong")
    covered = check_packed_coverage(LAYER_OUT_DIR, plan, quant_sources)
    solver_mode_counts: dict[str, int] = {}
    for lg in layer_logs.values():
        for st in lg["stability"].values():
            solver_mode_counts[st["solver_mode"]] = solver_mode_counts.get(st["solver_mode"], 0) + 1
        for bank in lg.get("experts", {}).values():
            for mode, n in bank["solver_modes"].items():
                solver_mode_counts[mode] = solver_mode_counts.get(mode, 0) + n
    del h_cal_cpu
    gc.collect()

    # Final true-causal KL vs BF16 per domain, PPL, top-1 agreement, paired 32-token block bootstrap
    print(f"\n=== FINAL true-causal KL evaluation: " + ", ".join(
        f"{dom} {len(eval_rows[dom])}x{SEQ_LEN - eval_start_by_dom[dom]} tokens" for dom in domains) + " ===", flush=True)
    lm_head_w = BF.get(head_key).to(device=DEV, dtype=torch.bfloat16)

    def head_logits(h: torch.Tensor) -> torch.Tensor:
        z = F.linear(h, lm_head_w).float()
        return z if logit_cap is None else torch.tanh(z / logit_cap) * logit_cap

    ref_norm = {dom: norm_mod(bf16_states[dom]).cpu() for dom in domains}
    targets = {dom: torch.tensor([t for ch in eval_rows[dom] for t in ch[eval_start_by_dom[dom]:]], dtype=torch.long, device=DEV)
               for dom in domains}
    ntok = {dom: len(eval_rows[dom]) * (SEQ_LEN - eval_start_by_dom[dom]) for dom in domains}
    kl_arr = {dom: {a: np.zeros(ntok[dom], dtype=np.float64) for a in arms} for dom in domains}
    nll_arr = {dom: {a: np.zeros(ntok[dom], dtype=np.float64) for a in arms} for dom in domains}
    top_arr = {dom: {a: np.zeros(ntok[dom], dtype=np.float64) for a in arms} for dom in domains}

    with torch.no_grad():
        body_norm = {a: {dom: norm_mod(states[a][dom]) for dom in domains} for a in body_arms}
        for dom in domains:
            s_eval = eval_start_by_dom[dom]
            hb = ref_norm[dom].to(DEV)[:, s_eval - 1 : -1, :].reshape(-1, full_cfg.hidden_size)
            tgt = targets[dom]
            hidden_flat = {"BF16_reference": hb}
            for a in body_arms:
                hidden_flat[a] = body_norm[a][dom][:, s_eval - 1 : -1, :].reshape(-1, full_cfg.hidden_size)
            bs = 64
            for i0 in range(0, ntok[dom], bs):
                i1 = min(i0 + bs, ntok[dom])
                idx = torch.arange(i1 - i0, device=DEV)
                ref_logits = head_logits(hb[i0:i1])
                ref_logp = F.log_softmax(ref_logits, dim=-1)
                ref_p = ref_logp.exp()
                ref_top1 = ref_logits.argmax(dim=-1)
                nll_arr[dom]["BF16_reference"][i0:i1] = (-ref_logp[idx, tgt[i0:i1]]).cpu().numpy()
                top_arr[dom]["BF16_reference"][i0:i1] = 1.0
                for a in body_arms:
                    logits = head_logits(hidden_flat[a][i0:i1])
                    logp = F.log_softmax(logits, dim=-1)
                    kl_arr[dom][a][i0:i1] = (ref_p * (ref_logp - logp)).sum(dim=-1).cpu().numpy()
                    nll_arr[dom][a][i0:i1] = (-logp[idx, tgt[i0:i1]]).cpu().numpy()
                    top_arr[dom][a][i0:i1] = (logits.argmax(dim=-1) == ref_top1).float().cpu().numpy()

    results = {a: {dom: {
        "kl": round(float(kl_arr[dom][a].mean()), 8),
        "nll": round(float(nll_arr[dom][a].mean()), 8),
        "ppl": round(float(math.exp(nll_arr[dom][a].mean())), 5),
        "top1_agreement": round(float(top_arr[dom][a].mean()), 6),
    } for dom in domains} for a in arms}
    comparisons = [("V2_GPTQ_W4A16", "RTN_W4A16"), ("V2_GPTQ_W4A8", "RTN_W4A16"), ("V2_GPTQ_W4A8", "V2_GPTQ_W4A16")]
    if "V2_GPTQ_AUTO" in arms:
        comparisons += [("V2_GPTQ_AUTO", "RTN_W4A16"), ("V2_GPTQ_AUTO", "V2_GPTQ_W4A16")]
    paired = {f"{a}_minus_{b}": {dom: blk32_paired_ci_windowed(kl_arr[dom][a], kl_arr[dom][b],
                                                               win_len=SEQ_LEN - eval_start_by_dom[dom])
                                 for dom in domains}
              for a, b in comparisons}
    moe_meta = {}
    if quant_sources:
        moe_meta = {"quantized_expert_matrices": quantized_expert_count, "min_expert_tokens": min_tokens,
                    "min_expert_tokens_setting": args.min_expert_tokens,
                    "expert_hessian_fp64_gib_per_layer_max": round(peak_hessian_gib, 3)}
    out = {
        "experiment": f"V2 family run: sequential closed-loop Full-H uncentered GPTQ into {format_version}",
        "meta": {
            "bf16_dir": Path(BF16_DIR).name,
            "architectures": cfg_raw.get("architectures"),
            "num_layers": num_layers,
            "device_name": _device_name(DEV),
            "format_version": f"{format_version} (xe2_dpas_native_v1)",
            "quantizer": QUANTIZER,
            "quantized_modules_count": quantized_count,
            "packed_projections_in_layer_files": covered,
            "damp_by_group": DAMP_BY_GROUP,
            "eval_domains": domains,
            "skip_patterns": args.skip_patterns,
            "stability_guard": {"sqnr_margin_db": GUARD_SQNR_MARGIN_DB, "diag_damp_ladder": list(GUARD_DIAG_DAMP),
                                "iso_damp_ladder": list(GUARD_ISO_DAMP), "diag_floor": GUARD_DIAG_FLOOR,
                                "solver_modes": solver_mode_counts},
            **moe_meta,
            **({"chat_eval": chat_info} if chat_info else {}),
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
                        **{f"{dom}__{a}": kl_arr[dom][a] for dom in domains for a in arms})

    print("\n=== V2 FAMILY CAUSAL SCOREBOARD ===", flush=True)
    for a in arms:
        r = results[a]
        print(f"  {a:16s} | " + " | ".join(
            f"{dom.upper()} KL={r[dom]['kl']:.6f} PPL={r[dom]['ppl']:7.3f} T1={r[dom]['top1_agreement']*100:5.2f}%"
            for dom in domains), flush=True)
    BF.close()
    print(f"[DONE] finished in {time.perf_counter()-t0_all:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
