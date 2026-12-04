"""Unified HF-INT4-G16 linear operator dispatch.

Backends:
* ``native``: zero-copy hardened Xe2 XMX DPAS / fused decode kernels through
  Level-Zero.  Currently bf16-only and conservative about 2D-block-io alignment.
* ``triton``: universal fp16/bf16 baseline for every legal shape.
* ``auto``: native when its exact preconditions hold, otherwise Triton.

A caller may force ``backend='native'``; unsupported shapes then raise instead
of falling back.  Under ``auto`` every Triton fallback logs its cause once.

The rank-2 entry point is also registered as a PyTorch custom operator.  This
is essential in vLLM's default fullgraph compilation mode: Dynamo treats the
complete dispatch/kernels as an opaque accelerator operation instead of trying
to trace Python runtime decisions, Triton launch machinery, or the Level-Zero
extension loader.
"""
from __future__ import annotations

import functools
import os

import torch

from . import kernels_triton as tk
from . import native_l0
from .format import had_block_for_k, make_hadamard, unpack_xebit3_reference

# Largest M the fused native W4A16 decode kernels cover (hf_decode_fused_m1..m8).
NATIVE_DECODE_MAX_M = 8

# Largest M that ``mode='auto'`` sends to the fused W4A16 decode.  Larger batches use W4A8 DPAS.
# 4 is the 0.2.0 policy: on a B70 the W4A8 DPAS kernel is faster than the 8-row W4A16 decode at
# M = 8 (164 us against 253 us per call, measured), so 8 is an explicit opt-in.
DECODE_MAX_M_ENV = "HF_INT4_G16_DECODE_MAX_M"
DECODE_MAX_M_DEFAULT = 4
DECODE_MAX_M_ALLOWED = (4, 8)


@functools.lru_cache(maxsize=None)
def _parse_decode_max_m(raw: str | None) -> int:
    if raw is None:
        return DECODE_MAX_M_DEFAULT
    for allowed in DECODE_MAX_M_ALLOWED:
        if raw == str(allowed):
            return allowed
    raise ValueError(
        f"hf_int4_g16: {DECODE_MAX_M_ENV}={raw!r}, expected one of "
        f"{[str(a) for a in DECODE_MAX_M_ALLOWED]} (default {DECODE_MAX_M_DEFAULT})")


MODE_ENV = "HF_INT4_G16_MODE"
BACKEND_ENV = "HF_INT4_G16_BACKEND"
# Sentinel for callers whose mode/backend comes from the process environment.  The
# vLLM layer passes it so a compiled graph never holds the boot-time value as a
# constant: vLLM's compile cache key does not cover plugin env vars.
FROM_ENV = "env"


def env_choice(name: str, default: str, choices: set[str]) -> str:
    v = os.environ.get(name, default).strip().lower()
    if v not in choices:
        raise ValueError(f"hf_int4_g16: {name}={v!r}, expected one of {sorted(choices)}")
    return v


def env_linear_mode() -> str:
    return env_choice(MODE_ENV, "w4a16", {"auto", "w4a16", "w4a8"})


def env_backend() -> str:
    return env_choice(BACKEND_ENV, "auto", {"auto", "native", "triton"})


def env_biascorr_mode() -> str:
    return env_choice("HF_INT4_G16_BIASCORR_MODE", "default", {"default", "off", "neg_zero"})


def decode_max_m() -> int:
    """Validated ``HF_INT4_G16_DECODE_MAX_M``: the largest M that ``mode='auto'`` runs as W4A16 decode."""
    return _parse_decode_max_m(os.environ.get(DECODE_MAX_M_ENV))


def _validate_linear_inputs(
    x: torch.Tensor,
    q_pack: torch.Tensor,
    u_pack: torch.Tensor,
    d_row: torch.Tensor,
    signs: torch.Tensor,
    bias: torch.Tensor | None = None,
    bias_corr: torch.Tensor | None = None,
) -> tuple[int, int, int]:
    """Validate the packed operator contract before any backend is selected.

    Geometry, dtype, device and packed-layout violations are invalid input in
    every backend.  In contrast, an aligned/native-only fast-path property such
    as bf16 storage, a 16-byte base address or absence of a model bias is not
    judged here; those cases may legitimately continue to Triton under ``auto``.
    """
    if x.ndim != 2:
        raise ValueError(f"x must be rank-2 [M,K], got shape {tuple(x.shape)}")
    if q_pack.ndim != 2:
        raise ValueError(f"q_pack must be rank-2 [K//8,N], got shape {tuple(q_pack.shape)}")
    if u_pack.ndim != 2:
        raise ValueError(f"u_pack must be rank-2 [K//64,N], got shape {tuple(u_pack.shape)}")
    if d_row.ndim != 1:
        raise ValueError(f"d_row must be rank-1 [N], got shape {tuple(d_row.shape)}")
    if signs.ndim != 1:
        raise ValueError(f"signs must be rank-1 [K], got shape {tuple(signs.shape)}")

    m, k = x.shape
    had_block_for_k(k)
    if q_pack.shape[0] * 8 != k:
        raise ValueError(f"q_pack K mismatch: shape {tuple(q_pack.shape)} for activation K={k}")
    if u_pack.shape[0] * 64 != k:
        raise ValueError(f"u_pack K mismatch: shape {tuple(u_pack.shape)} for activation K={k}")
    if q_pack.shape[1] != u_pack.shape[1]:
        raise ValueError(f"q_pack/u_pack N mismatch: {q_pack.shape[1]} != {u_pack.shape[1]}")
    n = int(q_pack.shape[1])
    if d_row.shape != (n,):
        raise ValueError(f"d_row shape {tuple(d_row.shape)} != ({n},)")
    if signs.shape != (k,):
        raise ValueError(f"signs shape {tuple(signs.shape)} != ({k},)")

    tensors = [("x", x), ("q_pack", q_pack), ("u_pack", u_pack), ("d_row", d_row), ("signs", signs)]
    if bias is not None:
        tensors.append(("bias", bias))
    if bias_corr is not None:
        tensors.append(("bias_corr", bias_corr))
    for name, t in tensors[1:]:
        if t.device != x.device:
            raise ValueError(f"{name} device {t.device} != x device {x.device}")

    if q_pack.dtype != torch.int32:
        raise ValueError(f"q_pack must be int32, got {q_pack.dtype}")
    if u_pack.dtype != torch.int16:
        raise ValueError(f"u_pack must be int16, got {u_pack.dtype}")
    if d_row.dtype != torch.float32:
        raise ValueError(f"d_row must be float32, got {d_row.dtype}")
    if signs.dtype != torch.int8:
        raise ValueError(f"signs must be int8, got {signs.dtype}")
    if bias is not None and bias.shape != (n,):
        raise ValueError(f"bias shape {tuple(bias.shape)} != ({n},)")
    if bias_corr is not None:
        if bias_corr.shape != (n,):
            raise ValueError(f"bias_corr shape {tuple(bias_corr.shape)} != ({n},)")
        if bias_corr.dtype != torch.float32:
            raise ValueError(f"bias_corr must be float32, got {bias_corr.dtype}")

    # Packed bit containers are defined as dense canonical storage.  Triton
    # indexes that layout directly and must not silently interpret a strided view.
    for name, t in (("q_pack", q_pack), ("u_pack", u_pack), ("d_row", d_row), ("signs", signs)):
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous canonical packed storage")
    if bias is not None and not bias.is_contiguous():
        raise ValueError("bias must be contiguous")
    if bias_corr is not None and not bias_corr.is_contiguous():
        raise ValueError("bias_corr must be contiguous")
    return int(m), int(k), n


def _native_unsupported(x2: torch.Tensor, q_pack: torch.Tensor, u_pack: torch.Tensor,
                        d_row: torch.Tensor, signs: torch.Tensor, n: int,
                        model_bias: torch.Tensor | None, bias_corr: torch.Tensor | None, mode: str) -> str | None:
    return native_l0.native_unsupported_reason(
        x2, n, bias_present=model_bias is not None,
        signs=signs, q_pack=q_pack, u_pack=u_pack, d_row=d_row, bias_corr=bias_corr, dpas=mode == "w4a8",
    )


def _linear2d_impl(
    x: torch.Tensor,
    q_pack: torch.Tensor,
    u_pack: torch.Tensor,
    d_row: torch.Tensor,
    signs: torch.Tensor,
    bias: torch.Tensor | None = None,
    bias_corr: torch.Tensor | None = None,
    backend: str = "auto",
    mode: str = "auto",
    had_block: int = 0,
) -> torch.Tensor:
    """Compute one quantized linear for rank-2 ``x``.

    ``had_block=0`` infers the Hadamard block from ``K`` (``had_block_for_k``).
    A row-sharded Had64 layer whose local shard is an even multiple of 128
    passes ``had_block=64`` explicitly so it is never rotated as Had128.
    """
    m, k, n = _validate_linear_inputs(x, q_pack, u_pack, d_row, signs, bias, bias_corr)
    if had_block not in (0, 64, 128) or (had_block and k % had_block != 0):
        raise ValueError(f"invalid had_block={had_block} for K={k}")
    if mode == FROM_ENV:
        mode = env_linear_mode()
    if backend == FROM_ENV:
        backend = env_backend()
    if mode == "auto":
        mode = "w4a16" if m <= decode_max_m() else "w4a8"
    if mode not in ("w4a16", "w4a8"):
        raise ValueError(f"unknown mode {mode}")
    if mode == "w4a8" and k > native_l0.NATIVE_K_MAX:
        raise ValueError(f"K={k} exceeds the safe W4A8 INT32 accumulation bound {native_l0.NATIVE_K_MAX}")
    if backend not in ("auto", "native", "triton"):
        raise ValueError(f"unknown backend {backend}")
    # Read per call like mode and backend: a compiled graph must not keep one boot's choice.
    # off is a true null pointer, not a zero-filled tensor.
    if bias_corr is not None and env_biascorr_mode() == "off":
        bias_corr = None
    if m == 0:
        return torch.empty((0, n), device=x.device, dtype=x.dtype)

    unsupported = _native_unsupported(x, q_pack, u_pack, d_row, signs, n, bias, bias_corr, mode)
    native_ok = unsupported is None
    use_native = backend == "native" or (backend == "auto" and native_ok)
    if backend == "native" and not native_ok:
        raise RuntimeError(
            "native HF-INT4-G16 preconditions not met "
            f"(dtype={x.dtype}, contiguous={x.is_contiguous()}, M={m}, N={n}, K={k}, "
            f"model_bias={bias is not None}): {unsupported}; choose backend='triton' explicitly"
        )

    if use_native:
        if mode == "w4a16":
            if m <= NATIVE_DECODE_MAX_M:
                return native_l0.decode_native(x, signs, q_pack, u_pack, d_row, bias_corr, had_block=had_block)
            return native_l0.w4a16_tile_native(x, signs, q_pack, u_pack, d_row, bias_corr, had_block=had_block)
        return native_l0.w4a8_native(x, signs, q_pack, u_pack, d_row, bias_corr, had_block=had_block)
    elif backend == "auto":
        native_l0.log_triton_fallback_once(
            (mode, n, k, str(x.dtype)), f"mode={mode}, N={n}, K={k}: {unsupported}")

    if mode == "w4a16":
        return tk.w4a16_linear(x, q_pack, u_pack, d_row, signs, bias, bias_corr, x.dtype, had_block=had_block)
    return tk.w4a8_linear(x, q_pack, u_pack, d_row, signs, bias, bias_corr, x.dtype, had_block=had_block)


@torch.library.custom_op("hf_int4_g16_xpu::linear2d", mutates_args=())
def _linear2d_custom(
    x: torch.Tensor,
    q_pack: torch.Tensor,
    u_pack: torch.Tensor,
    d_row: torch.Tensor,
    signs: torch.Tensor,
    bias: torch.Tensor | None,
    bias_corr: torch.Tensor | None,
    backend: str,
    mode: str,
    had_block: int = 0,
) -> torch.Tensor:
    return _linear2d_impl(x, q_pack, u_pack, d_row, signs, bias, bias_corr, backend, mode, had_block)


@_linear2d_custom.register_fake
def _linear2d_fake(x, q_pack, u_pack, d_row, signs, bias, bias_corr, backend, mode, had_block=0):
    if x.ndim != 2:
        raise ValueError(f"expected rank-2 input, got {tuple(x.shape)}")
    return torch.empty((x.shape[0], d_row.shape[0]), device=x.device, dtype=x.dtype)


def hf_int4_g16_linear2d(
    x: torch.Tensor,
    q_pack: torch.Tensor,
    u_pack: torch.Tensor,
    d_row: torch.Tensor,
    signs: torch.Tensor,
    bias: torch.Tensor | None = None,
    bias_corr: torch.Tensor | None = None,
    backend: str = "auto",
    mode: str = "auto",
    had_block: int = 0,
) -> torch.Tensor:
    """Compute one quantized linear for rank-2 ``x``.

    ``mode='auto'`` uses fused W4A16 decode for M up to ``HF_INT4_G16_DECODE_MAX_M``
    (4 by default, 8 on request) and W4A8 DPAS for larger batches.  ``mode='w4a16'``
    or ``'w4a8'`` forces the math path; forced W4A16 uses fused native decode for
    M up to 8 and tiled native W4A16 for M > 8.
    """
    if torch.compiler.is_compiling():
        return _linear2d_custom(x, q_pack, u_pack, d_row, signs, bias, bias_corr, backend, mode, had_block)
    # Eager decode is latency-critical.  Python custom-op dispatch costs roughly
    # 90 us/call in this container; use the same implementation directly in
    # eager mode and reserve the opaque op for Dynamo/fullgraph tracing.
    return _linear2d_impl(x, q_pack, u_pack, d_row, signs, bias, bias_corr, backend, mode, had_block)


def hf_int4_g16_linear(
    x: torch.Tensor,
    q_pack: torch.Tensor,
    u_pack: torch.Tensor,
    d_row: torch.Tensor,
    signs: torch.Tensor,
    bias: torch.Tensor | None = None,
    bias_corr: torch.Tensor | None = None,
    backend: str = "auto",
    mode: str = "auto",
    had_block: int = 0,
) -> torch.Tensor:
    """N-dimensional input wrapper matching ``torch.nn.functional.linear`` semantics."""
    sh = x.shape
    x2 = x.reshape(-1, sh[-1])
    y = hf_int4_g16_linear2d(
        x2, q_pack, u_pack, d_row, signs, bias, bias_corr, backend=backend, mode=mode, had_block=had_block
    )
    return y.reshape(*sh[:-1], y.shape[-1])


def _validate_xebit3_linear_inputs(
    x: torch.Tensor,
    q_pack: torch.Tensor,
    u_pack: torch.Tensor,
    d_row: torch.Tensor,
    signs: torch.Tensor,
    bias: torch.Tensor | None = None,
    bias_corr: torch.Tensor | None = None,
) -> tuple[int, int, int]:
    if x.ndim != 2:
        raise ValueError(f"x must be rank-2 [M,K], got shape {tuple(x.shape)}")
    if q_pack.ndim != 2:
        raise ValueError(f"q_pack must be rank-2 [3*(K//32),N], got shape {tuple(q_pack.shape)}")
    if u_pack.ndim != 2:
        raise ValueError(f"u_pack must be rank-2 [K//64,N], got shape {tuple(u_pack.shape)}")
    if d_row.ndim != 1:
        raise ValueError(f"d_row must be rank-1 [N], got shape {tuple(d_row.shape)}")
    if signs.ndim != 1:
        raise ValueError(f"signs must be rank-1 [K], got shape {tuple(signs.shape)}")

    m, k = x.shape
    had_block_for_k(k)
    if q_pack.shape[0] != 3 * (k // 32):
        raise ValueError(f"XeBit3 q_pack K mismatch: shape {tuple(q_pack.shape)} for activation K={k}")
    if u_pack.shape[0] * 64 != k:
        raise ValueError(f"u_pack K mismatch: shape {tuple(u_pack.shape)} for activation K={k}")
    if q_pack.shape[1] != u_pack.shape[1]:
        raise ValueError(f"q_pack/u_pack N mismatch: {q_pack.shape[1]} != {u_pack.shape[1]}")
    n = int(q_pack.shape[1])
    if d_row.shape != (n,):
        raise ValueError(f"d_row shape {tuple(d_row.shape)} != ({n},)")
    if signs.shape != (k,):
        raise ValueError(f"signs shape {tuple(signs.shape)} != ({k},)")

    tensors = [("x", x), ("q_pack", q_pack), ("u_pack", u_pack), ("d_row", d_row), ("signs", signs)]
    if bias is not None:
        tensors.append(("bias", bias))
    if bias_corr is not None:
        tensors.append(("bias_corr", bias_corr))
    for name, t in tensors[1:]:
        if t.device != x.device:
            raise ValueError(f"{name} device {t.device} != x device {x.device}")

    if q_pack.dtype != torch.int32:
        raise ValueError(f"q_pack must be int32, got {q_pack.dtype}")
    if u_pack.dtype != torch.int16:
        raise ValueError(f"u_pack must be int16, got {u_pack.dtype}")
    if d_row.dtype != torch.float32:
        raise ValueError(f"d_row must be float32, got {d_row.dtype}")
    if signs.dtype != torch.int8:
        raise ValueError(f"signs must be int8, got {signs.dtype}")
    if bias is not None and bias.shape != (n,):
        raise ValueError(f"bias shape {tuple(bias.shape)} != ({n},)")
    if bias_corr is not None:
        if bias_corr.shape != (n,):
            raise ValueError(f"bias_corr shape {tuple(bias_corr.shape)} != ({n},)")
        if bias_corr.dtype != torch.float32:
            raise ValueError(f"bias_corr must be float32, got {bias_corr.dtype}")
    for name, t in (("q_pack", q_pack), ("u_pack", u_pack), ("d_row", d_row), ("signs", signs)):
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous canonical packed storage")
    if bias is not None and not bias.is_contiguous():
        raise ValueError("bias must be contiguous")
    if bias_corr is not None and not bias_corr.is_contiguous():
        raise ValueError("bias_corr must be contiguous")
    return int(m), int(k), n


def _xebit3_cpu_reference(
    x: torch.Tensor,
    q_pack: torch.Tensor,
    u_pack: torch.Tensor,
    d_row: torch.Tensor,
    signs: torch.Tensor,
    bias: torch.Tensor | None,
    bias_corr: torch.Tensor | None,
    mode: str,
    had_block: int,
) -> torch.Tensor:
    k = x.shape[1]
    block = had_block if had_block else had_block_for_k(k)
    h = make_hadamard(block, x.device, torch.float32)
    xr = ((x.float() * signs.float()).reshape(-1, block) @ h).reshape(x.shape)
    wi8 = unpack_xebit3_reference(q_pack, u_pack)
    if mode == "w3a8":
        sx = xr.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127.0
        xi = torch.round(xr / sx).clamp(-127.0, 127.0)
        y = (xi @ wi8.float().t()) * (sx * d_row[None, :])
    else:
        y = (xr @ wi8.float().t()) * d_row[None, :]
    if bias is not None:
        y = y + bias.float()[None, :]
    if bias_corr is not None:
        y = y + bias_corr.float()[None, :]
    return y.to(x.dtype)


def _xebit3_linear2d_impl(
    x: torch.Tensor,
    q_pack: torch.Tensor,
    u_pack: torch.Tensor,
    d_row: torch.Tensor,
    signs: torch.Tensor,
    bias: torch.Tensor | None = None,
    bias_corr: torch.Tensor | None = None,
    backend: str = "auto",
    mode: str = "auto",
    had_block: int = 0,
) -> torch.Tensor:
    m, k, n = _validate_xebit3_linear_inputs(x, q_pack, u_pack, d_row, signs, bias, bias_corr)
    if had_block not in (0, 64, 128) or (had_block and k % had_block != 0):
        raise ValueError(f"invalid had_block={had_block} for K={k}")
    if mode == FROM_ENV:
        mode = env_linear_mode()
    if backend == FROM_ENV:
        backend = env_backend()
    if mode == "auto":
        mode = "w3a16" if m <= decode_max_m() else "w3a8"
    elif mode == "w4a16":
        mode = "w3a16"
    elif mode == "w4a8":
        mode = "w3a8"
    if mode not in ("w3a16", "w3a8"):
        raise ValueError(f"unknown XeBit3 mode {mode}")
    if mode == "w3a8" and k > native_l0.NATIVE_K_MAX:
        raise ValueError(f"K={k} exceeds the safe W3A8 INT32 accumulation bound {native_l0.NATIVE_K_MAX}")
    if backend not in ("auto", "native", "triton"):
        raise ValueError(f"unknown backend {backend}")
    if bias_corr is not None and env_biascorr_mode() == "off":
        bias_corr = None
    if m == 0:
        return torch.empty((0, n), device=x.device, dtype=x.dtype)

    unsupported = native_l0.xebit3_native_unsupported_reason(
        x, n, bias_present=bias is not None,
        signs=signs, q_pack=q_pack, u_pack=u_pack, d_row=d_row, bias_corr=bias_corr,
    )
    native_ok = unsupported is None
    use_native = backend == "native" or (backend == "auto" and native_ok)
    if backend == "native" and not native_ok:
        raise RuntimeError(
            "native XeBit3 preconditions not met "
            f"(dtype={x.dtype}, contiguous={x.is_contiguous()}, M={m}, N={n}, K={k}, "
            f"model_bias={bias is not None}): {unsupported}; choose backend='triton' explicitly"
        )
    if use_native:
        if mode == "w3a16":
            if m == 1:
                return native_l0.decode_xebit3_native(x, signs, q_pack, u_pack, d_row, bias_corr, had_block=had_block)
            return native_l0.w3a16_tile_native(x, signs, q_pack, u_pack, d_row, bias_corr, had_block=had_block)
        return native_l0.w3a8_native(x, signs, q_pack, u_pack, d_row, bias_corr, had_block=had_block)
    elif backend == "auto" and x.device.type == "xpu":
        native_l0.log_triton_fallback_once(
            ("xebit3", mode, n, k, str(x.dtype)), f"xebit3 mode={mode}, N={n}, K={k}: {unsupported}"
        )

    if x.device.type == "cpu":
        return _xebit3_cpu_reference(x, q_pack, u_pack, d_row, signs, bias, bias_corr, mode, had_block)
    if mode == "w3a16":
        return tk.w3a16_linear(x, q_pack, u_pack, d_row, signs, bias, bias_corr, x.dtype, had_block=had_block)
    return tk.w3a8_linear(x, q_pack, u_pack, d_row, signs, bias, bias_corr, x.dtype, had_block=had_block)


@torch.library.custom_op("hf_int4_g16_xpu::xebit3_linear2d", mutates_args=())
def _xebit3_linear2d_custom(
    x: torch.Tensor,
    q_pack: torch.Tensor,
    u_pack: torch.Tensor,
    d_row: torch.Tensor,
    signs: torch.Tensor,
    bias: torch.Tensor | None,
    bias_corr: torch.Tensor | None,
    backend: str,
    mode: str,
    had_block: int = 0,
) -> torch.Tensor:
    return _xebit3_linear2d_impl(x, q_pack, u_pack, d_row, signs, bias, bias_corr, backend, mode, had_block)


@_xebit3_linear2d_custom.register_fake
def _xebit3_linear2d_fake(x, q_pack, u_pack, d_row, signs, bias, bias_corr, backend, mode, had_block=0):
    if x.ndim != 2:
        raise ValueError(f"expected rank-2 input, got {tuple(x.shape)}")
    return torch.empty((x.shape[0], d_row.shape[0]), device=x.device, dtype=x.dtype)


def xebit3_g16_linear2d(
    x: torch.Tensor,
    q_pack: torch.Tensor,
    u_pack: torch.Tensor,
    d_row: torch.Tensor,
    signs: torch.Tensor,
    bias: torch.Tensor | None = None,
    bias_corr: torch.Tensor | None = None,
    backend: str = "auto",
    mode: str = "auto",
    had_block: int = 0,
) -> torch.Tensor:
    if torch.compiler.is_compiling():
        return _xebit3_linear2d_custom(x, q_pack, u_pack, d_row, signs, bias, bias_corr, backend, mode, had_block)
    return _xebit3_linear2d_impl(x, q_pack, u_pack, d_row, signs, bias, bias_corr, backend, mode, had_block)


def xebit3_g16_linear(
    x: torch.Tensor,
    q_pack: torch.Tensor,
    u_pack: torch.Tensor,
    d_row: torch.Tensor,
    signs: torch.Tensor,
    bias: torch.Tensor | None = None,
    bias_corr: torch.Tensor | None = None,
    backend: str = "auto",
    mode: str = "auto",
    had_block: int = 0,
) -> torch.Tensor:
    """N-dimensional XeBit3 G16 linear matching ``torch.nn.functional.linear`` semantics."""
    sh = x.shape
    x2 = x.reshape(-1, sh[-1])
    y = xebit3_g16_linear2d(
        x2, q_pack, u_pack, d_row, signs, bias, bias_corr, backend=backend, mode=mode, had_block=had_block
    )
    return y.reshape(*sh[:-1], y.shape[-1])
