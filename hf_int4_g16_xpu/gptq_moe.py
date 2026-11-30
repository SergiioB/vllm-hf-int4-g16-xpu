"""Routed-expert pieces of the Full-H GPTQ quantizer (``gptq_family``): per-expert Hessians and expert forwards.

Every supported routed-expert block (Gemma-4, OLMoE, Qwen3-MoE, Qwen3.5-MoE) is a ``*Experts`` module with
two stacked parameters, ``gate_up_proj`` ``[E, 2I, H]`` and ``down_proj`` ``[E, H, I]``, an ``act_fn``, and
``forward(hidden_states [T, H], top_k_index [T, K], top_k_weights [T, K])``.  Per expert ``e`` the module
computes ``down[e] @ (act(gate[e] @ x) * (up[e] @ x))`` for the tokens routed to it.

Hessians.  ``gate_proj`` and ``up_proj`` of one expert see the same routed inputs ``x_e`` (one ``H_in[e]``,
``[H, H]``); ``down_proj`` sees ``h_e = act(gate(x_e)) * up(x_e)`` (one ``H_down[e]``, ``[I, I]``).  Both are
taken in the rotated basis of the projection's own width, and position 0 of every sequence is excluded, like
the dense linears.  Each ``addmm_`` accumulates in FP32 on the device; ``flush`` adds the partial sum into an FP64
host Hessian.  ``take`` hands an expert's mean Hessians to the solver and drops them from the host.

Host memory of one layer is ``E * (H^2 + I^2) * 8`` bytes at most (:func:`expert_hessian_gib`), and shrinks
while the experts are solved one after the other.  Gemma-4-26B-A4B (E=128, H=2816, I=704): 8.04 GiB.

Cold experts.  An expert that received fewer than ``min_tokens`` routed tokens has a Hessian of rank below
that count; GPTQ on it fits noise, and the stability guard cannot see it because it judges a candidate on the same
Hessian.  ``gptq_family`` writes the RTN solution for it and labels it ``COLD_EXPERT_MODE``.  The default threshold
is ``"auto"``: ``max(MIN_EXPERT_TOKENS_FLOOR, hidden_size)``, the count at which ``H_in`` can have full rank
(:func:`resolve_min_expert_tokens`).
"""
from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from .format import rotate_had_noperm

MIN_EXPERT_TOKENS_FLOOR = 64
MIN_EXPERT_TOKENS_AUTO = "auto"
COLD_EXPERT_MODE = "rtn_cold_expert"
_FORWARD_ARGS = ("hidden_states", "top_k_index", "top_k_weights")


def parse_min_expert_tokens(text: str) -> int | str:
    """``--min-expert-tokens`` value: ``"auto"`` or an integer of at least 1 (``argparse.ArgumentTypeError`` otherwise)."""
    if text == MIN_EXPERT_TOKENS_AUTO:
        return text
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be '{MIN_EXPERT_TOKENS_AUTO}' or an integer, got {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def resolve_min_expert_tokens(setting: int | str, hidden_size: int) -> int:
    """The cold-expert threshold in tokens: an explicit integer as given, ``"auto"`` as
    ``max(MIN_EXPERT_TOKENS_FLOOR, hidden_size)`` (2816 for Gemma-4-26B-A4B)."""
    if setting == MIN_EXPERT_TOKENS_AUTO:
        return max(MIN_EXPERT_TOKENS_FLOOR, int(hidden_size))
    if isinstance(setting, bool) or not isinstance(setting, int) or setting < 1:
        raise ValueError(f"min expert tokens must be '{MIN_EXPERT_TOKENS_AUTO}' or an integer >= 1, got {setting!r}")
    return setting


def expert_hessian_gib(num_experts: int, hidden: int, inter: int) -> float:
    """FP64 host bytes (GiB) of every expert Hessian of one layer: ``E * (H^2 + I^2) * 8``."""
    return num_experts * (hidden * hidden + inter * inter) * 8 / 2**30


def is_experts_module(module: torch.nn.Module) -> bool:
    """A fused routed-expert block (the same test ``calibration`` uses)."""
    return type(module).__name__.endswith("Experts") and hasattr(module, "gate_up_proj")


def _forward_inputs(args: tuple, kwargs: dict) -> dict:
    got = dict(zip(_FORWARD_ARGS, args))
    got.update(kwargs)
    missing = [n for n in _FORWARD_ARGS if n not in got]
    if missing:
        raise RuntimeError(f"routed experts were called without {missing}")
    return got


def routed_tokens(top_k_index: torch.Tensor, seq_len: int, num_experts: int) -> list[torch.Tensor]:
    """Token rows routed to each expert, position 0 of every sequence excluded.

    ``top_k_index`` is ``[B * seq_len, K]`` (flattened sequences).  Returns ``num_experts`` index tensors.
    """
    t, k = top_k_index.shape
    if t % seq_len:
        raise RuntimeError(f"routed experts received {t} tokens, not a multiple of the sequence length {seq_len}; "
                           "cannot exclude position zero")
    tok = torch.arange(t, device=top_k_index.device).repeat_interleave(k)
    expert = top_k_index.reshape(-1)
    keep = (tok % seq_len) != 0
    tok, expert = tok[keep], expert[keep]
    order = torch.argsort(expert, stable=True)
    counts = torch.bincount(expert[order], minlength=num_experts).tolist()
    return list(torch.split(tok[order], counts))


class ExpertHessians:
    """Forward pre-hook (``with_kwargs=True``) on one experts module that accumulates ``H_in[e]``, ``H_down[e]``."""

    def __init__(self, module: torch.nn.Module, seq_len: int, signs_in: torch.Tensor, signs_down: torch.Tensor,
                 device: torch.device | str):
        self.num_experts, two_i, self.hidden = (int(x) for x in module.gate_up_proj.shape)
        self.inter = two_i // 2
        if tuple(module.down_proj.shape) != (self.num_experts, self.hidden, self.inter):
            raise ValueError(f"experts gate_up_proj {tuple(module.gate_up_proj.shape)} and down_proj "
                             f"{tuple(module.down_proj.shape)} are not [E,2I,H] and [E,H,I]")
        self.seq_len = seq_len
        self.signs_in, self.signs_down = signs_in, signs_down
        self.dev = torch.device(device)
        n = self.num_experts
        self._dev: dict[str, list[torch.Tensor | None]] = {"in": [None] * n, "down": [None] * n}
        self._cpu: dict[str, list[torch.Tensor | None]] = {"in": [None] * n, "down": [None] * n}
        self.counts = [0] * n
        self.calls = 0

    def _accumulate(self, which: str, e: int, xr: torch.Tensor) -> None:
        if self._dev[which][e] is None:
            k = xr.shape[1]
            self._dev[which][e] = torch.zeros((k, k), device=self.dev, dtype=torch.float32)
        self._dev[which][e].addmm_(xr.T, xr)

    @torch.no_grad()
    def __call__(self, module: torch.nn.Module, args: tuple, kwargs: dict) -> None:
        got = _forward_inputs(args, kwargs)
        hidden, top_k_index = got["hidden_states"], got["top_k_index"]
        if hidden.ndim != 2 or hidden.shape[1] != self.hidden:
            raise RuntimeError(f"routed experts received hidden states {tuple(hidden.shape)}, expected [T,{self.hidden}]")
        self.calls += 1
        for e, rows in enumerate(routed_tokens(top_k_index, self.seq_len, self.num_experts)):
            if rows.numel() == 0:
                continue
            x = hidden[rows]
            gate, up = F.linear(x, module.gate_up_proj[e]).chunk(2, dim=-1)
            h = module.act_fn(gate) * up
            self._accumulate("in", e, rotate_had_noperm(x.float(), self.signs_in))
            self._accumulate("down", e, rotate_had_noperm(h.float(), self.signs_down))
            self.counts[e] += int(rows.numel())

    def flush(self) -> None:
        """Add the device partial sums into the FP64 host Hessians and clear them."""
        for which in ("in", "down"):
            for e, dev in enumerate(self._dev[which]):
                if dev is None:
                    continue
                host = dev.cpu().double()
                self._cpu[which][e] = host if self._cpu[which][e] is None else self._cpu[which][e].add_(host)
                dev.zero_()

    def drop(self, e: int) -> None:
        """Forget expert ``e``'s Hessians (a cold expert is not solved with them)."""
        self._cpu["in"][e] = self._cpu["down"][e] = None

    def release_device(self) -> None:
        self._dev = {"in": [None] * self.num_experts, "down": [None] * self.num_experts}

    def take(self, e: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean ``(H_in, H_down)`` of expert ``e`` (FP64, host); the stored sums are dropped."""
        if self.counts[e] == 0 or self._cpu["in"][e] is None or self._cpu["down"][e] is None:
            raise ValueError(f"expert {e} has no routed tokens, so it has no Hessian")
        n = float(self.counts[e])
        h_in, h_dn = self._cpu["in"][e] / n, self._cpu["down"][e] / n
        self._cpu["in"][e] = self._cpu["down"][e] = None
        return h_in, h_dn


def w4a8_experts_forward(module: torch.nn.Module, tables: list[dict], signs_in: torch.Tensor,
                         signs_down: torch.Tensor, gemm):
    """A ``forward`` for the experts module whose three matmuls per expert run as W4A8.

    ``tables[e][proj] = (wi8_t [K, N] int8, d_row [N])`` for ``proj`` in gate / up / down, ``gemm(xr, wi8_t, d_row)``
    the live W4A8 matmul on the rotated activation.  Routing, ``act_fn`` and the weighted ``index_add_`` follow the
    transformers experts loop.
    """
    def forward(hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        mask = F.one_hot(top_k_index, num_classes=module.num_experts).permute(2, 1, 0)
        for e in torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()[:, 0].tolist():
            pos, tok = torch.where(mask[e])
            cur = hidden_states[tok]
            xr = rotate_had_noperm(cur.float(), signs_in)
            gate = gemm(xr, *tables[e]["gate"]).to(cur.dtype)
            up = gemm(xr, *tables[e]["up"]).to(cur.dtype)
            hr = rotate_had_noperm((module.act_fn(gate) * up).float(), signs_down)
            y = gemm(hr, *tables[e]["down"]).to(cur.dtype) * top_k_weights[tok, pos, None]
            out.index_add_(0, tok, y.to(out.dtype))
        return out
    return forward
