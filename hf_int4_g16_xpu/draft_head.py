"""Opt-in reduced-vocabulary ``hf_int4_g16`` draft ``lm_head`` for speculative decoding.

A drafter only proposes tokens; the target verifies them with its own full BF16 ``lm_head``.  The draft head may
therefore be a smaller, cheaper copy: this module packs ``K`` chosen rows of the target's ``lm_head`` in the
``hf_int4_g16`` format (Hadamard rotation, INT4 x UINT4 group-16, native packed words) together with ``id_map``, the
full-vocabulary token id of each reduced row.  For Qwen3.8-27B (K = 32,768 of 248,320 rows, hidden 5120) that is
89,260,032 bytes read per draft step against 335,544,320 for the BF16 reduced head and 2,542,796,800 for the full one.

What stays untouched.  The target's BF16 ``lm_head`` is only ever read: it is not quantized, replaced or modified
in place, so the verify logits and the emitted tokens do not change.  The head only decides which tokens are
proposed (acceptance), never which are accepted.

Fail closed.  Every function raises ``ValueError`` when the artifact and the live head disagree: unknown or missing
tensors, wrong dtype or shape, an ``id_map`` that is unsorted, out of range, duplicated or does not match its digest,
a different Hadamard seed, a non-positive or non-finite ``d_row``, a full-head fingerprint from another checkpoint,
reduced rows that differ from the live rows ``id_map`` names, packed columns that differ from a fresh quantization
of those rows, and a logit probe that disagrees with the BF16 rows.  ``full=True`` re-quantizes every reduced row.

File layout (safetensors):

  lm_head.q_pack  int32 [K_hidden // 8, N]    lm_head.d_row   float32 [N]
  lm_head.u_pack  int16 [K_hidden // 64, N]   lm_head.id_map  int64 [N]
  metadata: id_map_sha256, fingerprint_rows / fingerprint_sha256 (live head), reduced_fingerprint_rows /
            reduced_fingerprint_sha256 (reduced BF16 rows), had_seed, vocab_size, reduced_rows, hidden_size

Rows of the format are independent (per-row ``d_row``, per-16-group ``u``, signs depend on the hidden size only), so
the artifact equals the same rows sliced out of a full-head quantization bit for bit.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from .format import (
    HAD_SEED,
    had_block_for_k,
    quantize_pack_hf_int4,
    rotate_had_noperm,
    signs_for_k,
    unpack_hf_int4_reference,
)

VARIANT = "hf_int4_g16-reduced-lm_head/1"
TENSORS = ("q_pack", "u_pack", "d_row", "id_map")
REQUIRED_META = ("id_map_sha256", "fingerprint_rows", "fingerprint_sha256", "reduced_fingerprint_rows",
                 "reduced_fingerprint_sha256", "had_seed", "vocab_size", "reduced_rows")
MIN_ROWS = 1024
MIN_PROBE_COSINE = 0.98
PROBE_SEED = 1128
PROBE_ROWS = 4
BACKENDS = ("auto", "reference", "native", "triton")
_TIED_EMBEDDING_NAMES = ("model.embed_tokens.weight", "model.language_model.embed_tokens.weight")


@dataclass(frozen=True)
class ReducedHead:
    """The packed reduced head: ``q_pack``/``u_pack``/``d_row`` for ``N`` rows and their full-vocabulary ids."""

    q_pack: torch.Tensor
    u_pack: torch.Tensor
    d_row: torch.Tensor
    id_map: torch.Tensor
    meta: dict[str, str]

    @property
    def rows(self) -> int:
        return int(self.id_map.numel())

    @property
    def hidden_size(self) -> int:
        return int(self.q_pack.shape[0]) * 8

    @property
    def weight_bytes(self) -> int:
        """Bytes one draft step reads (``id_map`` is only indexed on the selected rows)."""
        return sum(t.numel() * t.element_size() for t in (self.q_pack, self.u_pack, self.d_row))


def fingerprint_rows(n_rows: int) -> list[int]:
    """Up to ten rows spread over ``[0, n_rows)``, the first two and the last always included."""
    if n_rows < 2:
        raise ValueError(f"need at least 2 rows to fingerprint, got {n_rows}")
    picks = {0, 1, n_rows - 1} | {n_rows * i // 8 for i in range(1, 8)}
    return sorted(picks)


def rows_sha256(weight: torch.Tensor, rows: list[int]) -> str:
    """SHA-256 over the raw 16-bit words of the listed rows of a BF16 or FP16 matrix."""
    if weight.ndim != 2 or weight.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"expected a BF16 or FP16 [rows, hidden] matrix, got {weight.dtype} {tuple(weight.shape)}")
    if not rows or min(rows) < 0 or max(rows) >= weight.shape[0]:
        raise ValueError(f"fingerprint rows {rows[:4]}... are outside [0, {weight.shape[0]})")
    picked = weight.index_select(0, torch.tensor(rows, dtype=torch.long, device=weight.device))
    return hashlib.sha256(picked.contiguous().cpu().view(torch.int16).numpy().tobytes()).hexdigest()


def id_map_sha256(id_map: torch.Tensor) -> str:
    return hashlib.sha256(id_map.contiguous().cpu().numpy().tobytes()).hexdigest()


def check_id_map(ids: list[int], vocab: int, what: str = "id_map") -> None:
    """Sorted, unique, in range, at least ``MIN_ROWS`` long."""
    if len(ids) < MIN_ROWS or ids != sorted(set(ids)) or ids[0] < 0 or ids[-1] >= vocab:
        raise ValueError(f"{what}: need at least {MIN_ROWS} sorted unique ids in [0, {vocab}), got {len(ids)}")


def read_vocab_file(path: str | Path, vocab: int) -> list[int]:
    """Whitespace separated token ids (one per line), validated by :func:`check_id_map`."""
    try:
        ids = [int(t) for t in Path(path).read_text().split()]
    except ValueError as e:
        raise ValueError(f"{path}: not a list of integer token ids: {e}") from None
    check_id_map(ids, vocab, str(path))
    return ids


def read_lm_head_tensor(model_dir: str | Path, tensor_name: str | None = None) -> torch.Tensor:
    """The BF16 head matrix of a checkpoint directory (safetensors index or a single ``model.safetensors``).

    Without ``tensor_name``: ``lm_head.weight``, else the input embedding when ``config.json`` ties the weights.
    """
    root = Path(model_dir)
    index = root / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text())["weight_map"]
    else:
        with safe_open(str(root / "model.safetensors"), framework="pt") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}
    if tensor_name is None:
        config = json.loads((root / "config.json").read_text())
        tied = bool(config.get("tie_word_embeddings") or (config.get("text_config") or {}).get("tie_word_embeddings"))
        candidates = ["lm_head.weight"] + (list(_TIED_EMBEDDING_NAMES) if tied else [])
        tensor_name = next((c for c in candidates if c in weight_map), None)
        if tensor_name is None:
            raise ValueError(f"{root}: no lm_head.weight, and no tied input embedding to use instead; "
                             "pass the tensor name explicitly")
    if tensor_name not in weight_map:
        raise ValueError(f"{root}: tensor {tensor_name!r} is not in the checkpoint")
    with safe_open(str(root / weight_map[tensor_name]), framework="pt") as f:
        return f.get_tensor(tensor_name)


def _pack_rows(rows: torch.Tensor, chunk_rows: int, device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    qs, us, ds = [], [], []
    for s0 in range(0, rows.shape[0], chunk_rows):
        packed = quantize_pack_hf_int4(rows[s0:s0 + chunk_rows], seed=HAD_SEED, device=device)
        qs.append(packed["q_pack"].cpu())
        us.append(packed["u_pack"].cpu())
        ds.append(packed["d_row"].cpu())
    return torch.cat(qs, dim=1).contiguous(), torch.cat(us, dim=1).contiguous(), torch.cat(ds).contiguous()


def build_reduced_head(lm_head: torch.Tensor, id_map: list[int], *, chunk_rows: int = 8192,
                       device: str = "cpu") -> ReducedHead:
    """Quantize the rows of ``lm_head`` listed in ``id_map`` (sorted unique token ids).  ``lm_head`` is only read."""
    if lm_head.ndim != 2 or lm_head.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"lm_head must be a BF16 or FP16 [vocab, hidden] matrix, got {lm_head.dtype} "
                         f"{tuple(lm_head.shape)}")
    vocab, hidden = lm_head.shape
    had_block_for_k(hidden)
    if chunk_rows < 1:
        raise ValueError(f"chunk_rows must be at least 1, got {chunk_rows}")
    check_id_map(id_map, vocab)
    ids = torch.tensor(id_map, dtype=torch.int64)
    rows = lm_head.index_select(0, ids.to(lm_head.device)).contiguous()
    q, u, d = _pack_rows(rows, chunk_rows, device)
    if not bool(torch.isfinite(d).all()) or not bool((d > 0).all()):
        raise ValueError("quantization produced a non-finite or non-positive d_row")
    full_rows, reduced_rows = fingerprint_rows(vocab), fingerprint_rows(len(id_map))
    meta = {
        "format": "pt", "variant": VARIANT, "quantizer": "hf_int4_g16 quantize_pack_hf_int4",
        "id_map_sha256": id_map_sha256(ids), "had_seed": str(HAD_SEED), "vocab_size": str(vocab),
        "reduced_rows": str(len(id_map)), "hidden_size": str(hidden),
        "fingerprint_rows": json.dumps(full_rows), "fingerprint_sha256": rows_sha256(lm_head, full_rows),
        "reduced_fingerprint_rows": json.dumps(reduced_rows), "reduced_fingerprint_sha256": rows_sha256(rows, reduced_rows),
    }
    return ReducedHead(q, u, d, ids, meta)


def save_reduced_head(head: ReducedHead, path: str | Path) -> None:
    tensors = {f"lm_head.{name}": getattr(head, name) for name in TENSORS}
    save_file(tensors, str(path), metadata=head.meta)


def _meta_int(meta: dict[str, str], key: str, path) -> int:
    try:
        return int(meta[key])
    except ValueError:
        raise ValueError(f"{path}: metadata {key}={meta[key]!r} is not an integer") from None


def load_reduced_head(path: str | Path) -> ReducedHead:
    """Read and structurally validate an artifact; compare it with the live head via :func:`check_against_lm_head`."""
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        names = set(f.keys())
        wanted = {f"lm_head.{name}" for name in TENSORS}
        if names != wanted:
            raise ValueError(f"{path}: tensors {sorted(names ^ wanted)} are missing or unknown (expected {sorted(wanted)})")
        q, u, d, ids = (f.get_tensor(f"lm_head.{name}") for name in TENSORS)
    missing = [k for k in REQUIRED_META if k not in meta]
    if missing:
        raise ValueError(f"{path}: metadata is missing {missing}")
    vocab, n = (_meta_int(meta, k, path) for k in ("vocab_size", "reduced_rows"))
    if _meta_int(meta, "had_seed", path) != HAD_SEED:
        raise ValueError(f"{path}: Hadamard seed {meta['had_seed']} != {HAD_SEED}")
    if q.ndim != 2:
        raise ValueError(f"{path}: q_pack must be rank-2, got shape {tuple(q.shape)}")
    hidden = int(q.shape[0]) * 8
    had_block_for_k(hidden)
    if "hidden_size" in meta and _meta_int(meta, "hidden_size", path) != hidden:
        raise ValueError(f"{path}: metadata hidden_size {meta['hidden_size']} != q_pack rows x 8 = {hidden}")
    if (q.dtype, u.dtype, d.dtype, ids.dtype) != (torch.int32, torch.int16, torch.float32, torch.int64):
        raise ValueError(f"{path}: dtypes {q.dtype}/{u.dtype}/{d.dtype}/{ids.dtype}, expected int32/int16/float32/int64")
    if (tuple(q.shape), tuple(u.shape), tuple(d.shape), tuple(ids.shape)) != (
            (hidden // 8, n), (hidden // 64, n), (n,), (n,)):
        raise ValueError(f"{path}: shapes q{tuple(q.shape)} u{tuple(u.shape)} d{tuple(d.shape)} id_map{tuple(ids.shape)} "
                         f"do not match {n} rows of hidden size {hidden}")
    check_id_map(ids.tolist(), vocab, f"{path}: id_map")
    if id_map_sha256(ids) != meta["id_map_sha256"]:
        raise ValueError(f"{path}: id_map does not match its recorded sha256")
    if not bool(torch.isfinite(d).all()) or not bool((d > 0).all()):
        raise ValueError(f"{path}: d_row must be finite and positive")
    return ReducedHead(q, u, d, ids, meta)


def _json_rows(head: ReducedHead, key: str, limit: int) -> list[int]:
    try:
        rows = json.loads(head.meta[key])
    except ValueError:
        raise ValueError(f"metadata {key} is not JSON") from None
    if (not isinstance(rows, list) or not rows or not all(isinstance(r, int) and not isinstance(r, bool) for r in rows)
            or min(rows) < 0 or max(rows) >= limit):
        raise ValueError(f"metadata {key} must be a non-empty list of row numbers in [0, {limit})")
    return rows


def check_against_lm_head(head: ReducedHead, lm_head: torch.Tensor, *, full: bool = False, chunk_rows: int = 8192) -> None:
    """Raise ``ValueError`` unless ``head`` was built from exactly this ``lm_head``.

    Always: shape, full-head fingerprint, reduced rows against the live rows ``id_map`` names, and the packed columns
    of the fingerprinted reduced rows against a fresh quantization of those live rows (bit-exact).  ``full=True``
    does the last step for every row.
    """
    if lm_head.ndim != 2 or lm_head.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"lm_head must be a BF16 or FP16 [vocab, hidden] matrix, got {lm_head.dtype} {tuple(lm_head.shape)}")
    vocab, hidden = int(lm_head.shape[0]), int(lm_head.shape[1])
    if (vocab, hidden) != (int(head.meta["vocab_size"]), head.hidden_size):
        raise ValueError(f"lm_head {(vocab, hidden)} does not match the artifact's vocab {head.meta['vocab_size']} "
                         f"and hidden size {head.hidden_size}")
    full_rows = _json_rows(head, "fingerprint_rows", vocab)
    got = rows_sha256(lm_head, full_rows)
    if got != head.meta["fingerprint_sha256"]:
        raise ValueError(f"the artifact was built from a different lm_head (fingerprint {got} != "
                         f"{head.meta['fingerprint_sha256']})")
    live = lm_head.index_select(0, head.id_map.to(lm_head.device))
    red_rows = _json_rows(head, "reduced_fingerprint_rows", head.rows)
    if rows_sha256(live, red_rows) != head.meta["reduced_fingerprint_sha256"]:
        raise ValueError("the reduced rows differ from the live lm_head rows named by id_map")
    probe = list(range(head.rows)) if full else sorted(set(red_rows))
    for s0 in range(0, len(probe), chunk_rows):
        cols = torch.tensor(probe[s0:s0 + chunk_rows], dtype=torch.long)
        fresh = quantize_pack_hf_int4(live.index_select(0, cols.to(live.device)).contiguous(), seed=HAD_SEED, device="cpu")
        same = (torch.equal(fresh["q_pack"], head.q_pack.index_select(1, cols))
                and torch.equal(fresh["u_pack"], head.u_pack.index_select(1, cols))
                and torch.allclose(fresh["d_row"], head.d_row.index_select(0, cols), rtol=1e-6, atol=1e-7))
        if not same:
            raise ValueError(f"packed columns differ from a fresh quantization of the live rows "
                             f"(chunk starting at probe row {s0}); the artifact is edited or from another quantizer")


class ReducedInt4DraftHead:
    """Draft logits from the packed reduced rows; ``__call__`` scatters them into a ``-inf`` full-vocabulary row.

    ``backend='reference'`` runs the dequantized math in PyTorch on any device (validation, tests); ``auto``,
    ``native`` and ``triton`` run the plugin kernels on the XPU.
    """

    def __init__(self, head: ReducedHead, device: torch.device | str, *, backend: str = "auto"):
        if backend not in BACKENDS:
            raise ValueError(f"unknown backend {backend!r}, expected one of {BACKENDS}")
        self.device = torch.device(device)
        if backend == "auto" and self.device.type == "cpu":
            backend = "reference"
        if backend != "reference" and self.device.type == "cpu":
            raise ValueError(f"backend {backend!r} needs an XPU tensor; use 'reference' on the CPU")
        self.backend, self.vocab = backend, int(head.meta["vocab_size"])
        self.q, self.u, self.d = (t.to(self.device).contiguous() for t in (head.q_pack, head.u_pack, head.d_row))
        self.ids = head.id_map.to(self.device)
        self.signs = signs_for_k(head.hidden_size, HAD_SEED, "cpu").to(self.device)

    def reduced_logits(self, h: torch.Tensor) -> torch.Tensor:
        """``[M, N]`` logits of the reduced rows, in ``h.dtype``."""
        if h.ndim != 2 or h.shape[1] != self.q.shape[0] * 8:
            raise ValueError(f"hidden states must be [M, {self.q.shape[0] * 8}], got {tuple(h.shape)}")
        if self.backend == "reference":
            return self._reference_logits(h)
        from .ops import hf_int4_g16_linear

        return hf_int4_g16_linear(h.contiguous(), self.q, self.u, self.d, self.signs, backend=self.backend, mode="auto")

    def _reference_logits(self, h: torch.Tensor, chunk_rows: int = 4096) -> torch.Tensor:
        rotated = rotate_had_noperm(h.float(), self.signs)
        out = torch.empty((h.shape[0], self.ids.numel()), dtype=torch.float32, device=h.device)
        for s0 in range(0, self.ids.numel(), chunk_rows):
            s1 = min(s0 + chunk_rows, self.ids.numel())
            codes = unpack_hf_int4_reference(self.q[:, s0:s1].contiguous(), self.u[:, s0:s1].contiguous())
            out[:, s0:s1] = (rotated @ codes.float().T) * self.d[s0:s1]
        return out.to(h.dtype)

    def __call__(self, h: torch.Tensor) -> torch.Tensor:
        sub = self.reduced_logits(h)
        out = sub.new_full((h.shape[0], self.vocab), float("-inf"))
        out.index_copy_(1, self.ids, sub)
        return out

    def top_candidates(self, h: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Top-``k`` proposals as full-vocabulary token ids and their fp32 logits (a candidate-selector hook)."""
        values, local = torch.topk(self.reduced_logits(h), k, dim=-1)
        return self.ids.index_select(0, local.reshape(-1)).view_as(local), values.float()


@torch.no_grad()
def attach_reduced_head(lm_head: torch.Tensor, path: str | Path, *, backend: str = "auto", full: bool = False,
                        min_cosine: float = MIN_PROBE_COSINE) -> ReducedInt4DraftHead:
    """Load ``path``, prove it belongs to ``lm_head``, probe it and return the draft head.  ``lm_head`` is only read.

    The probe feeds fixed random hidden states through the draft head and the live BF16 rows: the logit shape,
    the ``-inf`` count, the argmax range and the per-row cosine (at least ``min_cosine``) must all hold.
    """
    head = load_reduced_head(path)
    check_against_lm_head(head, lm_head, full=full)
    draft = ReducedInt4DraftHead(head, lm_head.device, backend=backend)
    gen = torch.Generator(device="cpu").manual_seed(PROBE_SEED)
    h = (torch.randn(PROBE_ROWS, head.hidden_size, generator=gen) * 2.0).to(device=lm_head.device, dtype=lm_head.dtype)
    got = draft(h).float()
    vocab, n = draft.vocab, head.rows
    if tuple(got.shape) != (PROBE_ROWS, vocab) or int(torch.isinf(got).sum()) != PROBE_ROWS * (vocab - n):
        raise ValueError(f"draft head returned logits {tuple(got.shape)} with the wrong number of -inf cells")
    ref = F.linear(h, lm_head.index_select(0, draft.ids)).float()
    cos = float(F.cosine_similarity(got.index_select(1, draft.ids), ref, dim=1).min())
    if not cos >= min_cosine:
        raise ValueError(f"draft head disagrees with the BF16 rows on the probe (min row cosine {cos:.4f} < {min_cosine})")
    if not bool(torch.isin(got.argmax(1), draft.ids).all()):
        raise ValueError("argmax returned an id outside id_map")
    return draft


def _cli_parser():
    import argparse

    ap = argparse.ArgumentParser(description="Build or verify a reduced-vocabulary hf_int4_g16 draft lm_head.")
    sub = ap.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="quantize the listed rows of a checkpoint's lm_head")
    build.add_argument("--model-dir", required=True, help="BF16 checkpoint directory (config.json, safetensors)")
    build.add_argument("--vocab-file", required=True, help="token ids to keep, whitespace separated, sorted unique")
    build.add_argument("--out", required=True, help="output .safetensors file")
    build.add_argument("--tensor-name", default=None, help="head tensor (default: lm_head.weight, or the tied embedding)")
    build.add_argument("--chunk-rows", type=int, default=8192)
    build.add_argument("--device", default="cpu", help="quantization device (cpu is enough; xpu:0 is faster)")
    check = sub.add_parser("verify", help="prove an artifact belongs to a checkpoint's lm_head")
    check.add_argument("--artifact", required=True)
    check.add_argument("--model-dir", required=True)
    check.add_argument("--tensor-name", default=None)
    check.add_argument("--full", action="store_true", help="re-quantize every reduced row (slow on the CPU)")
    check.add_argument("--no-probe", action="store_true", help="skip the logit probe (structure and rows only)")
    return ap


def main(argv=None) -> int:
    args = _cli_parser().parse_args(argv)
    lm_head = read_lm_head_tensor(args.model_dir, args.tensor_name)
    if args.command == "build":
        head = build_reduced_head(lm_head, read_vocab_file(args.vocab_file, int(lm_head.shape[0])),
                                  chunk_rows=args.chunk_rows, device=args.device)
        save_reduced_head(head, args.out)
        print(f"wrote {args.out}: {head.rows} of {lm_head.shape[0]} rows, {head.weight_bytes} bytes read per draft step "
              f"({lm_head.shape[0] * lm_head.shape[1] * lm_head.element_size() / head.weight_bytes:.1f}x smaller than the "
              f"full BF16 head)")
        return 0
    if args.no_probe:
        head = load_reduced_head(args.artifact)
        check_against_lm_head(head, lm_head, full=args.full)
    else:
        attach_reduced_head(lm_head, args.artifact, backend="reference", full=args.full)
    print(f"OK: {args.artifact} belongs to the lm_head of {args.model_dir}" + (" (every row re-quantized)" if args.full else ""))
    return 0
