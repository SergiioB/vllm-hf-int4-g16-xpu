"""Exact HF-INT4-G16 bit layout and quantization math.

Canonical production layout (Xe2 DPAS native, little-endian):

* ``q_pack``: int32 bit container, shape ``[K // 8, N]``.  The uint32 word at
  ``[r, n]`` describes eight consecutive input positions ``base = 8*r`` for
  output row ``n``.  Byte ``b`` (bits ``8*b+7:8*b``) has low nibble
  ``q(base+b)+8`` and high nibble ``q(base+4+b)+8``.  This nibble interleaving
  is exactly what the Xe2 XMX DPAS kernels consume; it is not the naive
  adjacent-pair layout.
* ``u_pack``: int16 bit container, shape ``[K // 64, N]``.  The uint16 word at
  ``[r, n]`` contains ``u-1`` nibbles for groups ``4*r+j`` at bits ``4*j``.
* ``d_row``: fp32 ``[N]`` row scale.  Reconstruction before bias correction is
  ``D[n] * (q[n,k] * u[n,k//16])``.
* ``bias_corr``: optional fp32 ``[N]``, added once in the fp32 epilogue.

Rotation: contiguous non-permuted blockwise Sylvester Hadamard.  Both weights
and activations are transformed as ``z = (x * signs) @ H_B`` per block, where
signs are generated on CPU with torch generator seed ``had_seed * 100003 + K``
and values in {-1,+1}.  The converter reference and this loader use seed 101.

The block size ``B`` is a pure function of the projection's global ``K``
(:func:`had_block_for_k`): 128 when ``K % 128 == 0``, else 64 when
``K % 64 == 0`` (every block of that projection is 64 wide), else the
projection is not representable.  The packed containers are the same for both,
because ``u_pack`` already groups 64 positions per word.

Format versions: ``hf_int4_g16/1`` holds dense Had128 modules only.
``hf_int4_g16/2`` is required as soon as a checkpoint holds a Had64 projection
or packed MoE experts.  Expert tensors keep this bit layout but use the names
in :data:`EXPERT_TENSOR_SUFFIXES`.

Disk-contract note: ``xe2_dpas_native_v1`` is a distinct Xe2-native contract,
not a portable GPTQ/AWQ-style adjacent-nibble interchange format.  Loaders
must reject unknown ``layout`` or ``format_version`` values rather than trying
to reinterpret the bit containers.
"""
from __future__ import annotations

import hashlib
import math

import torch

FORMAT_VERSION = "hf_int4_g16/1"
FORMAT_VERSION_V2 = "hf_int4_g16/2"
FORMAT_VERSION_XEBIT3 = "xebit3_g16/1"
FORMAT_VERSION_XEBIT_MIXED = "xebit_mixed/1"
LAYOUT_V1 = "xe2_dpas_native_v1"
LAYOUT_XEBIT3_V1 = "xebit3_g16_v1"
LAYOUT_XEBIT_MIXED_V1 = "xebit_mixed_v1"
XEBIT_FAMILY = "XeBit"
XEBIT_TIER_4 = "XeBit4"
XEBIT_TIER_3 = "XeBit3"
XEBIT_TIER_MIXED = "XeBitMixed"
XEBIT_TIER_BY_FORMAT_VERSION = {
    FORMAT_VERSION: XEBIT_TIER_4,
    FORMAT_VERSION_V2: XEBIT_TIER_4,
    FORMAT_VERSION_XEBIT3: XEBIT_TIER_3,
    FORMAT_VERSION_XEBIT_MIXED: XEBIT_TIER_MIXED,
}
ROTATION_V1 = "Had128NoPerm"
ROTATION_V2 = "HadAutoNoPerm"
# The only block schedule hf_int4_g16/2 defines.  A different schedule (for
# example Had128 blocks plus a Had64 tail) needs a new format version.
HAD_BLOCK_RULE_V2 = "per projection: 128 if K % 128 == 0 else 64"
GROUP_SIZE = 16
HADAMARD_BLOCK = 128
HADAMARD_BLOCK_SMALL = 64
HAD_SEED = 101
XEBIT3_RATIOS = (0.65, 0.72, 0.78, 0.84, 0.90, 0.96, 1.02)
# Exact-zero 3-bit words for q = 0 -> q_plus4 = 4 = 0b100 (lo2 = 0, hi1 = 1).
Q_PACK3_ZERO_LO2 = 0
Q_PACK3_ZERO_HI1 = -1  # 0xFFFFFFFF as signed int32

# MoE expert tensors: logical packed role -> on-disk suffix.  vLLM derives the
# RoutedExperts parameter name from the suffix ("w13_" / "w2_" + suffix), and its
# GraniteMoeHybrid loader only finds names that match its fixed expert suffix
# list (".w13_qweight", ".w13_scale", ".w13_bias", ...).  The row scale is
# therefore "scale_super": "super_scales" would not be remapped.
EXPERT_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
EXPERT_TENSOR_SUFFIXES = {
    "q_pack": "qweight",
    "u_pack": "scales",
    "d_row": "scale_super",
    "bias_corr": "bias_corr",
}


def is_json_int(value) -> bool:
    """A JSON integer.  ``16.0`` and ``true`` compare equal to ints but are not."""
    return isinstance(value, int) and not isinstance(value, bool)


def xebit_tier_for_version(format_version: str) -> str:
    """Return the public XeBit tier name (e.g. ``XeBit4``) for a wire ``format_version``."""
    tier = XEBIT_TIER_BY_FORMAT_VERSION.get(format_version)
    if tier is None:
        raise ValueError(
            f"unknown XeBit format_version {format_version!r}; "
            f"supported: {sorted(XEBIT_TIER_BY_FORMAT_VERSION)}"
        )
    return tier


def had_block_for_k(k: int) -> int:
    """Hadamard block size of a projection with global input width ``k``."""
    k = int(k)
    if k > 0 and k % HADAMARD_BLOCK == 0:
        return HADAMARD_BLOCK
    if k > 0 and k % HADAMARD_BLOCK_SMALL == 0:
        return HADAMARD_BLOCK_SMALL
    raise ValueError(f"K must be a multiple of 128 (Had128) or of 64 (Had64); got K={k}")


def check_payload(role: str, tensor: torch.Tensor, what: str) -> None:
    """Value checks that header-only admission cannot make."""
    if role not in ("d_row", "bias_corr"):
        return
    if not torch.isfinite(tensor).all():
        raise ValueError(f"hf_int4_g16: {what} contains NaN or Inf")
    if role == "d_row" and not (tensor > 0).all():
        raise ValueError(f"hf_int4_g16: {what} row scales must be positive")


def make_hadamard(block: int, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Orthonormal Sylvester Hadamard matrix of size ``block`` (64 or 128)."""
    if block not in (HADAMARD_BLOCK_SMALL, HADAMARD_BLOCK):
        raise ValueError(f"unsupported Hadamard block {block}")
    h = torch.tensor([[1.0]], device=device, dtype=dtype)
    while h.shape[0] < block:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(block))


def make_had128(device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return make_hadamard(HADAMARD_BLOCK, device, dtype)


def signs_for_k(k: int, seed: int = HAD_SEED, device: torch.device | str = "cpu") -> torch.Tensor:
    """Deterministic sign vector.  The exact seed arithmetic is part of the format."""
    had_block_for_k(k)
    g = torch.Generator(device="cpu").manual_seed(int(seed) * 100003 + int(k))
    return (torch.randint(0, 2, (int(k),), generator=g) * 2 - 1).to(device=device, dtype=torch.int8)




def sign_sha256_for_k(k: int, seed: int = HAD_SEED) -> str:
    """SHA-256 of the raw little-endian int8 sign bytes for one global K."""
    return hashlib.sha256(signs_for_k(k, seed, "cpu").numpy().tobytes()).hexdigest()


def rotate_had_noperm(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Apply the canonical rotation to a tensor whose last dimension is the global K."""
    if x.shape[-1] != signs.numel():
        raise ValueError(f"K mismatch: x {tuple(x.shape)} signs {tuple(signs.shape)}")
    block = had_block_for_k(x.shape[-1])
    h = make_hadamard(block, x.device, torch.float32)
    xs = x.float() * signs.to(device=x.device, dtype=torch.float32)
    return (xs.reshape(-1, block) @ h).reshape(xs.shape)


def rotate_had128_noperm(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """:func:`rotate_had_noperm` restricted to Had128 geometry."""
    if x.shape[-1] % HADAMARD_BLOCK:
        raise ValueError(f"Had128 rotation needs K a multiple of 128, got {x.shape[-1]}")
    return rotate_had_noperm(x, signs)


def _q_u_from_logical(w_rot: torch.Tensor, ratios=(0.76, 0.82, 0.88, 0.94, 1.00, 1.06), chunk_n: int | None = None):
    """Progressive G16 quantizer exactly matching the exp8b reference."""
    n, k = w_rot.shape
    had_block_for_k(k)
    ng = k // GROUP_SIZE
    wg = w_rot.reshape(n, ng, GROUP_SIZE)
    row_amax = wg.abs().amax(dim=(1, 2)).clamp(min=1e-12)
    u_grid = torch.arange(1, 17, device=w_rot.device, dtype=torch.float32)
    best_row_err = torch.full((n,), 1e30, device=w_rot.device)
    best_d = torch.zeros(n, device=w_rot.device, dtype=torch.float32)
    best_q = torch.zeros((n, k), device=w_rot.device, dtype=torch.uint8)
    best_u = torch.zeros((n, ng), device=w_rot.device, dtype=torch.uint8)
    if chunk_n is None:
        chunk_n = 512 if k > 8192 else 1024
    for r in ratios:
        dc = (row_amax * float(r)) / 112.0
        re = torch.zeros(n, device=w_rot.device, dtype=torch.float32)
        qc = torch.empty((n, k), device=w_rot.device, dtype=torch.uint8)
        uc = torch.empty((n, ng), device=w_rot.device, dtype=torch.uint8)
        for s0 in range(0, n, chunk_n):
            s1 = min(s0 + chunk_n, n)
            wc = wg[s0:s1]
            sc = dc[s0:s1, None, None, None] * u_grid[None, None, None, :]
            qa = torch.round(wc.unsqueeze(-1) / sc).clamp(-8.0, 7.0)
            err = (wc.unsqueeze(-1) - qa * sc).pow(2).sum(dim=2)
            bi = err.argmin(dim=-1)
            re[s0:s1] = err.gather(-1, bi.unsqueeze(-1)).squeeze(-1).sum(dim=-1)
            uc[s0:s1] = bi.to(torch.uint8)
            qw = qa.gather(-1, bi.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, GROUP_SIZE, 1)).squeeze(-1)
            qc[s0:s1] = (qw + 8.0).to(torch.uint8).reshape(s1 - s0, k)
        m = re < best_row_err
        best_row_err = torch.where(m, re, best_row_err)
        best_d = torch.where(m, dc, best_d)
        best_q[m] = qc[m]
        best_u[m] = uc[m]
    return best_q, best_u, best_d


def pack_native_words(q_plus8: torch.Tensor, u_minus1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack logical arrays into the canonical Xe2-native int32/int16 bit containers.

    ``q_plus8`` is uint8 ``[N,K]`` with values q+8. ``u_minus1`` is uint8
    ``[N,K//16]`` with values u-1.  This implementation uses NumPy only for the
    final bit-container cast, making the little-endian bit layout explicit.
    """
    n, k = q_plus8.shape
    had_block_for_k(k)
    qcpu = q_plus8.detach().cpu().numpy().astype("uint32", copy=False)
    ucpu = u_minus1.detach().cpu().numpy().astype("uint32", copy=False)
    import numpy as np

    q64 = qcpu.reshape(n, k // 8, 8)
    words = np.zeros((n, k // 8), dtype=np.uint32)
    for b in range(4):
        words |= q64[:, :, b] << (8 * b)
        words |= q64[:, :, 4 + b] << (8 * b + 4)
    # Native layout is [K//8,N]; bytes inside each uint32 are little-endian.
    q_out = words.T.copy().view(np.int32)

    ng = k // GROUP_SIZE
    u64 = ucpu.reshape(n, k // 64, 4)
    uwords = np.zeros((n, k // 64), dtype=np.uint32)
    for j in range(4):
        uwords |= u64[:, :, j] << (4 * j)
    u_out = uwords.astype(np.uint16).T.copy().view(np.int16)
    return torch.from_numpy(q_out), torch.from_numpy(u_out)


def unpack_native_words(q_pack: torch.Tensor, u_pack: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of :func:`pack_native_words`: ``(q_plus8 [N,K] uint8, u_minus1 [N,K//16] uint8)``.

    Every 32-bit pattern is a legal ``q_pack`` word and every 16-bit pattern a legal
    ``u_pack`` word, so the unpack never fails; the useful check is that packing the
    result again gives the same bits (see ``tensor_manifest.verify_pack_unpack``).
    """
    import numpy as np

    if q_pack.dtype != torch.int32 or u_pack.dtype != torch.int16:
        raise ValueError(f"q_pack/u_pack must be int32/int16, got {q_pack.dtype}/{u_pack.dtype}")
    k8, n = q_pack.shape
    k = k8 * 8
    if tuple(u_pack.shape) != (k // 64, n) or k % 64:
        raise ValueError(f"packed shape mismatch q{tuple(q_pack.shape)} u{tuple(u_pack.shape)}")
    words = q_pack.detach().cpu().numpy().view(np.uint32).T  # [N, K//8]
    q = np.empty((n, k // 8, 8), dtype=np.uint8)
    for b in range(4):
        q[:, :, b] = (words >> (8 * b)) & 0xF
        q[:, :, 4 + b] = (words >> (8 * b + 4)) & 0xF
    uwords = u_pack.detach().cpu().numpy().view(np.uint16).T  # [N, K//64]
    u = np.empty((n, k // 64, 4), dtype=np.uint8)
    for j in range(4):
        u[:, :, j] = (uwords >> (4 * j)) & 0xF
    return torch.from_numpy(q.reshape(n, k)), torch.from_numpy(u.reshape(n, k // GROUP_SIZE))


@torch.no_grad()
def quantize_pack_hf_int4(
    weight: torch.Tensor,
    seed: int = HAD_SEED,
    device: torch.device | str | None = None,
    ratios=(0.76, 0.82, 0.88, 0.94, 1.00, 1.06),
) -> dict[str, torch.Tensor]:
    """Quantize a BF16/FP16/FP32 ``[N,K]`` weight and return canonical tensors.

    Returned tensors are CPU tensors suitable for safetensors serialization:
    ``q_pack`` int32 ``[K//8,N]``, ``u_pack`` int16 ``[K//64,N]`` and
    ``d_row`` fp32 ``[N]``.
    """
    if weight.ndim != 2:
        raise ValueError(f"weight must be rank-2 [N,K], got {tuple(weight.shape)}")
    n, k = weight.shape
    had_block_for_k(k)
    dev = torch.device(device) if device is not None else weight.device
    w = weight.to(device=dev, dtype=torch.float32)
    signs = signs_for_k(k, seed, dev).float()
    wr = rotate_had_noperm(w, signs)
    q, u, d = _q_u_from_logical(wr, ratios=ratios)
    qp, up = pack_native_words(q, u)
    return {"q_pack": qp, "u_pack": up, "d_row": d.detach().cpu().float().contiguous()}


def unpack_hf_int4_reference(q_pack: torch.Tensor, u_pack: torch.Tensor) -> torch.Tensor:
    """Decode canonical packed tensors to exact int8 ``[N,K]`` (q*u).

    This is deliberately straightforward PyTorch indexing and is the bit-exact
    oracle used by unit tests; it is not a performance path.
    """
    if q_pack.ndim != 2 or u_pack.ndim != 2:
        raise ValueError("q_pack and u_pack must be rank-2")
    k8, n = q_pack.shape
    k64, nu = u_pack.shape
    k = k8 * 8
    if k64 != k // 64 or nu != n:
        raise ValueError(f"packed shape mismatch q{tuple(q_pack.shape)} u{tuple(u_pack.shape)}")
    rows = torch.arange(k, device=q_pack.device)
    q32 = q_pack.to(torch.int64)[rows // 8, :].transpose(0, 1).contiguous()  # [N,K]
    q32 = q32 & 0xFFFFFFFF
    shifts = ((rows % 4) * 8 + ((rows % 8) // 4) * 4).to(q_pack.device)
    q = ((q32 >> shifts) & 0xF).to(torch.int16) - 8
    u16 = u_pack.to(torch.int64)[rows // 64, :].transpose(0, 1).contiguous() & 0xFFFF
    ushifts = (((rows // 16) % 4) * 4).to(q_pack.device)
    u = ((u16 >> ushifts) & 0xF).to(torch.int16) + 1
    return (q * u).to(torch.int8)


# Packed int32 word encoding eight signed-zero nibbles (q + 8 = 8 -> 0x88888888).
Q_PACK_ZERO_WORD = -0x77777778


def native_padded_n(n: int) -> int:
    """Smallest output width ``>= 32`` and divisible by ``16``.

    Native Xe2 2D block-IO kernels require ``N % 16 == 0`` (and ``N >= 32`` for
    W4A8 / Digit-DPAS).  Padding unaligned local shards (e.g. ``Qwen3.8-27B``
    ``in_proj_ba`` ``N=24`` at TP=4, or Granite ``Mamba in_proj`` ``N=1064``)
    keeps them on the native path; callers slice ``out[..., :n]``.
    """
    n = int(n)
    if n <= 0:
        raise ValueError(f"output width N must be positive, got {n}")
    return max(32, ((n + 15) // 16) * 16)


def pad_packed_output_columns(
    q_pack: torch.Tensor,
    u_pack: torch.Tensor,
    d_row: torch.Tensor,
    bias_corr: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, int]:
    """Pad packed output columns to :func:`native_padded_n` with exact-zero weights.

    Returns ``(q_pack, u_pack, d_row, bias_corr, n_unpadded)`` where
    ``n_unpadded == 0`` indicates no padding was needed.
    """
    n = int(q_pack.shape[1])
    n_pad = native_padded_n(n)
    if n_pad == n:
        return q_pack, u_pack, d_row, bias_corr, 0
    pad = n_pad - n
    q_pad = torch.nn.functional.pad(q_pack, (0, pad), value=Q_PACK_ZERO_WORD).contiguous()
    u_pad = torch.nn.functional.pad(u_pack, (0, pad), value=0).contiguous()
    d_pad = torch.nn.functional.pad(d_row, (0, pad), value=1.0).contiguous()
    bc_pad = torch.nn.functional.pad(bias_corr, (0, pad), value=0.0).contiguous() if bias_corr is not None else None
    return q_pad, u_pad, d_pad, bc_pad, n


def xebit_mixed_tier_label(avg_bpw: float) -> str:
    """Format a mixed-precision XeBit tier label, e.g. ``3.54 -> 'XeBit3.5m'``."""
    v = float(avg_bpw)
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"avg_bpw must be a positive finite number, got {avg_bpw!r}")
    return f"XeBit{v:.1f}m"


def _q_u_from_logical_xebit3(
    w_rot: torch.Tensor,
    ratios=XEBIT3_RATIOS,
    chunk_n: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Progressive G16 3-bit asymmetric quantizer (q in [-4, 3], u in [1..16])."""
    n, k = w_rot.shape
    had_block_for_k(k)
    ng = k // GROUP_SIZE
    wg = w_rot.reshape(n, ng, GROUP_SIZE)
    row_amax = wg.abs().amax(dim=(1, 2)).clamp(min=1e-12)
    u_grid = torch.arange(1, 17, device=w_rot.device, dtype=torch.float32)
    best_row_err = torch.full((n,), 1e30, device=w_rot.device)
    best_d = torch.zeros(n, device=w_rot.device, dtype=torch.float32)
    best_q = torch.zeros((n, k), device=w_rot.device, dtype=torch.uint8)
    best_u = torch.zeros((n, ng), device=w_rot.device, dtype=torch.uint8)
    if chunk_n is None:
        chunk_n = 512 if k > 8192 else 1024
    for r in ratios:
        dc = (row_amax * float(r)) / 48.0
        re = torch.zeros(n, device=w_rot.device, dtype=torch.float32)
        qc = torch.empty((n, k), device=w_rot.device, dtype=torch.uint8)
        uc = torch.empty((n, ng), device=w_rot.device, dtype=torch.uint8)
        for s0 in range(0, n, chunk_n):
            s1 = min(s0 + chunk_n, n)
            wc = wg[s0:s1]
            sc = dc[s0:s1, None, None, None] * u_grid[None, None, None, :]
            qa = torch.round(wc.unsqueeze(-1) / sc).clamp(-4.0, 3.0)
            err = (wc.unsqueeze(-1) - qa * sc).pow(2).sum(dim=2)
            bi = err.argmin(dim=-1)
            re[s0:s1] = err.gather(-1, bi.unsqueeze(-1)).squeeze(-1).sum(dim=-1)
            uc[s0:s1] = bi.to(torch.uint8)
            qw = qa.gather(-1, bi.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, GROUP_SIZE, 1)).squeeze(-1)
            qc[s0:s1] = (qw + 4.0).to(torch.uint8).reshape(s1 - s0, k)
        m = re < best_row_err
        best_row_err = torch.where(m, re, best_row_err)
        best_d = torch.where(m, dc, best_d)
        best_q[m] = qc[m]
        best_u[m] = uc[m]
    return best_q, best_u, best_d


def pack_xebit3_words(q_plus4: torch.Tensor, u_minus1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack logical XeBit3 G16 arrays into zero-waste int32/int16 bit containers.

    ``q_plus4`` is uint8 ``[N, K]`` with values ``q + 4 in [0..7]`` (``q in [-4, 3]``).
    ``u_minus1`` is uint8 ``[N, K // 16]`` with values ``u - 1 in [0..15]``.

    On-disk layout (``xebit3_g16_v1``, exact 3.000 + 0.250 bpw):
    * ``q_pack``: int32 ``[3 * (K // 32), N]``. For each 32-weight block ``b``:
      - row ``3*b + 0``: 16x 2-bit low bits for positions ``32*b + 0..15`` (LSB first)
      - row ``3*b + 1``: 16x 2-bit low bits for positions ``32*b + 16..31`` (LSB first)
      - row ``3*b + 2``: 32x 1-bit high bit (bit 2) for positions ``32*b + 0..31`` (LSB first)
    * ``u_pack``: int16 ``[K // 64, N]`` (identical bit layout to ``XeBit4``).
    """
    import numpy as np

    if q_plus4.ndim != 2 or u_minus1.ndim != 2:
        raise ValueError("q_plus4 and u_minus1 must be rank-2")
    n, k = q_plus4.shape
    had_block_for_k(k)
    if tuple(u_minus1.shape) != (n, k // GROUP_SIZE):
        raise ValueError(f"u_minus1 shape {tuple(u_minus1.shape)} != ({n}, {k // GROUP_SIZE})")
    qcpu = q_plus4.detach().cpu().numpy()
    if qcpu.size and (int(qcpu.min()) < 0 or int(qcpu.max()) > 7):
        raise ValueError("q_plus4 values must be in [0..7]")
    ucpu = u_minus1.detach().cpu().numpy()
    if ucpu.size and (int(ucpu.min()) < 0 or int(ucpu.max()) > 15):
        raise ValueError("u_minus1 values must be in [0..15]")

    nb = k // 32
    qb = qcpu.astype(np.uint32, copy=False).reshape(n, nb, 32)
    lo2 = qb & np.uint32(0x3)
    hi1 = (qb >> np.uint32(2)) & np.uint32(0x1)
    shifts_2 = (2 * np.arange(16, dtype=np.uint32))[None, None, :]
    shifts_1 = np.arange(32, dtype=np.uint32)[None, None, :]

    w_lo0 = np.bitwise_or.reduce(lo2[:, :, :16] << shifts_2, axis=2)
    w_lo1 = np.bitwise_or.reduce(lo2[:, :, 16:] << shifts_2, axis=2)
    w_hi = np.bitwise_or.reduce(hi1 << shifts_1, axis=2)
    q_words = np.stack([w_lo0, w_lo1, w_hi], axis=2).reshape(n, 3 * nb)
    q_out = q_words.T.copy().view(np.int32)

    u64 = ucpu.astype(np.uint32, copy=False).reshape(n, k // 64, 4)
    uwords = np.zeros((n, k // 64), dtype=np.uint32)
    for j in range(4):
        uwords |= u64[:, :, j] << np.uint32(4 * j)
    u_out = uwords.astype(np.uint16).T.copy().view(np.int16)
    return torch.from_numpy(q_out), torch.from_numpy(u_out)


def unpack_xebit3_words(q_pack: torch.Tensor, u_pack: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of :func:`pack_xebit3_words`: ``(q_plus4 [N, K] uint8, u_minus1 [N, K//16] uint8)``."""
    import numpy as np

    if q_pack.dtype != torch.int32 or u_pack.dtype != torch.int16:
        raise ValueError(f"q_pack/u_pack must be int32/int16, got {q_pack.dtype}/{u_pack.dtype}")
    if q_pack.ndim != 2 or u_pack.ndim != 2:
        raise ValueError("q_pack and u_pack must be rank-2")
    k3, n = q_pack.shape
    if k3 % 3 != 0:
        raise ValueError(f"XeBit3 q_pack row count {k3} must be divisible by 3")
    nb = k3 // 3
    k = nb * 32
    if tuple(u_pack.shape) != (k // 64, n) or k % 64:
        raise ValueError(f"packed XeBit3 shape mismatch q{tuple(q_pack.shape)} u{tuple(u_pack.shape)}")

    words = q_pack.detach().cpu().numpy().view(np.uint32).T.reshape(n, nb, 3)
    shifts_2 = (2 * np.arange(16, dtype=np.uint32))[None, None, :]
    shifts_1 = np.arange(32, dtype=np.uint32)[None, None, :]
    lo0 = (words[:, :, 0:1] >> shifts_2) & np.uint32(0x3)
    lo1 = (words[:, :, 1:2] >> shifts_2) & np.uint32(0x3)
    lo = np.concatenate([lo0, lo1], axis=2)
    hi = (words[:, :, 2:3] >> shifts_1) & np.uint32(0x1)
    q = (lo | (hi << np.uint32(2))).astype(np.uint8).reshape(n, k)

    uwords = u_pack.detach().cpu().numpy().view(np.uint16).T
    u = np.empty((n, k // 64, 4), dtype=np.uint8)
    for j in range(4):
        u[:, :, j] = (uwords >> np.uint16(4 * j)) & np.uint16(0xF)
    return torch.from_numpy(q), torch.from_numpy(u.reshape(n, k // GROUP_SIZE))


def unpack_xebit3_reference(q_pack: torch.Tensor, u_pack: torch.Tensor) -> torch.Tensor:
    """Independent PyTorch decoder for XeBit3 -> exact int8 ``[N, K]`` (``q * u in [-64, 48]``)."""
    if q_pack.ndim != 2 or u_pack.ndim != 2:
        raise ValueError("q_pack and u_pack must be rank-2")
    if q_pack.dtype != torch.int32 or u_pack.dtype != torch.int16:
        raise ValueError(f"q_pack/u_pack must be int32/int16, got {q_pack.dtype}/{u_pack.dtype}")
    k3, n = q_pack.shape
    if k3 % 3 != 0:
        raise ValueError(f"XeBit3 q_pack row count {k3} must be divisible by 3")
    nb = k3 // 3
    k = nb * 32
    if tuple(u_pack.shape) != (k // 64, n) or k % 64:
        raise ValueError(f"packed XeBit3 shape mismatch q{tuple(q_pack.shape)} u{tuple(u_pack.shape)}")
    dev = q_pack.device
    rows = torch.arange(k, device=dev)
    blk = rows // 32
    rin = rows % 32
    lo_row = blk * 3 + (rin // 16)
    hi_row = blk * 3 + 2
    lo32 = (q_pack.to(torch.int64)[lo_row, :].transpose(0, 1).contiguous()) & 0xFFFFFFFF
    hi32 = (q_pack.to(torch.int64)[hi_row, :].transpose(0, 1).contiguous()) & 0xFFFFFFFF
    lo_bits = ((lo32 >> ((rin % 16) * 2)) & 0x3).to(torch.int16)
    hi_bit = ((hi32 >> rin) & 0x1).to(torch.int16)
    q = (lo_bits | (hi_bit << 2)) - 4

    u16 = (u_pack.to(torch.int64)[rows // 64, :].transpose(0, 1).contiguous()) & 0xFFFF
    ushifts = ((rows // 16) % 4) * 4
    u = ((u16 >> ushifts) & 0xF).to(torch.int16) + 1
    return (q * u).to(torch.int8)


@torch.no_grad()
def quantize_pack_xebit3(
    weight: torch.Tensor,
    seed: int = HAD_SEED,
    device: torch.device | str | None = None,
    ratios=XEBIT3_RATIOS,
) -> dict[str, torch.Tensor]:
    """Quantize a BF16/FP16/FP32 ``[N, K]`` weight into canonical XeBit3 G16 tensors."""
    if weight.ndim != 2:
        raise ValueError(f"weight must be rank-2 [N, K], got {tuple(weight.shape)}")
    n, k = weight.shape
    had_block_for_k(k)
    dev = torch.device(device) if device is not None else weight.device
    w = weight.to(device=dev, dtype=torch.float32)
    signs = signs_for_k(k, seed, dev).float()
    wr = rotate_had_noperm(w, signs)
    q, u, d = _q_u_from_logical_xebit3(wr, ratios=ratios)
    qp, up = pack_xebit3_words(q, u)
    return {"q_pack": qp, "u_pack": up, "d_row": d.detach().cpu().float().contiguous()}


def pad_packed_xebit3_output_columns(
    q_pack: torch.Tensor,
    u_pack: torch.Tensor,
    d_row: torch.Tensor,
    bias_corr: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, int]:
    """Pad XeBit3 output columns to :func:`native_padded_n` with exact-zero weights."""
    n = int(q_pack.shape[1])
    n_pad = native_padded_n(n)
    if n_pad == n:
        return q_pack, u_pack, d_row, bias_corr, 0
    pad = n_pad - n
    q_pad = torch.nn.functional.pad(q_pack, (0, pad), value=Q_PACK3_ZERO_LO2).contiguous()
    # Every 3rd row (hi1 bit-plane) must be all-1s so q_plus4 = 4 -> q = 0.
    q_pad[2::3, n:] = Q_PACK3_ZERO_HI1
    u_pad = torch.nn.functional.pad(u_pack, (0, pad), value=0).contiguous()
    d_pad = torch.nn.functional.pad(d_row, (0, pad), value=1.0).contiguous()
    bc_pad = torch.nn.functional.pad(bias_corr, (0, pad), value=0.0).contiguous() if bias_corr is not None else None
    return q_pad, u_pad, d_pad, bc_pad, n
