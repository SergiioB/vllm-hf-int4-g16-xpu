"""Per-tensor SHA-256 manifest of an exported HF-INT4-G16 checkpoint.

``convert_hf_int4_g16.py`` writes ``tensor_sha256_manifest.json`` next to the shards.
Each entry holds the tensor name, its shard file, dtype, shape and the SHA-256 of the
raw tensor bytes (C order, little endian, no safetensors header).  Anyone who rebuilds
the checkpoint can compare these digests with the published ones::

    python3 -m hf_int4_g16_xpu.tensor_manifest /path/to/checkpoint [--pack-unpack]

The manifest also records the pack/unpack and ``d_row`` checks the exporter ran.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

from .format import pack_native_words, unpack_hf_int4_reference, unpack_native_words

MANIFEST_NAME = "tensor_sha256_manifest.json"
SCHEMA = "hf_int4_g16_tensor_sha256/1"
HASH_RULE = "sha256 of the raw tensor bytes, C order, little endian, without the safetensors header"
# Both suffix sets name the same three roles: dense linears and routed experts.
Q_SUFFIXES = (".q_pack", ".qweight")
U_SUFFIXES = {".q_pack": ".u_pack", ".qweight": ".scales"}
D_SUFFIXES = {".q_pack": ".d_row", ".qweight": ".scale_super"}


def tensor_sha256(t: torch.Tensor) -> str:
    """SHA-256 of the exact bytes of ``t``.  Works for bfloat16, which numpy has no dtype for."""
    flat = t.detach().cpu().contiguous().reshape(-1)
    return hashlib.sha256(flat.view(torch.uint8).numpy()).hexdigest()


def verify_pack_unpack(q_pack: torch.Tensor, u_pack: torch.Tensor, chunk_cols: int = 1024) -> None:
    """Raise ``ValueError`` unless the packed bits survive unpack and repack, and two decoders agree.

    1. ``pack_native_words(unpack_native_words(q, u))`` must equal ``(q, u)`` bit for bit.
    2. ``unpack_hf_int4_reference`` (an independent decoder) must equal ``(q_plus8 - 8) * (u_minus1 + 1)``.
    Columns are processed in chunks so a 22k-wide layer needs little host memory.
    """
    k8, n = q_pack.shape
    k = k8 * 8
    for n0 in range(0, n, chunk_cols):
        n1 = min(n0 + chunk_cols, n)
        q_chunk = q_pack[:, n0:n1].contiguous()
        u_chunk = u_pack[:, n0:n1].contiguous()
        q_plus8, u_minus1 = unpack_native_words(q_chunk, u_chunk)
        q2, u2 = pack_native_words(q_plus8, u_minus1)
        if not (torch.equal(q2, q_chunk) and torch.equal(u2, u_chunk)):
            raise ValueError(f"pack(unpack(.)) changed the bits in columns {n0}:{n1}")
        scale = (u_minus1.to(torch.int16) + 1).repeat_interleave(16, dim=1)
        want = ((q_plus8.to(torch.int16) - 8) * scale).to(torch.int8)
        if scale.shape[1] != k or not torch.equal(unpack_hf_int4_reference(q_chunk, u_chunk), want):
            raise ValueError(f"the two unpack implementations disagree in columns {n0}:{n1}")


def build_manifest(model_dir: Path, weight_map: dict[str, str], format_version: str) -> dict:
    """Hash every tensor in the written shards and run the pack/unpack and ``d_row`` checks.

    Reads the files on disk, so the digests describe what a user downloads.  Raises
    ``ValueError`` on a non-finite or non-positive ``d_row``, a non-finite ``bias_corr`` or a
    pack/unpack mismatch.
    """
    entries = []
    handles: dict[str, object] = {}

    def handle(shard: str):
        if shard not in handles:
            if len(handles) >= 2:
                handles.clear()
            handles[shard] = safe_open(str(model_dir / shard), framework="pt", device="cpu")
        return handles[shard]

    d_checked = bc_checked = pairs = 0
    for name in sorted(weight_map):
        shard = weight_map[name]
        h = handle(shard)
        t = h.get_tensor(name)
        if name.endswith((".d_row", ".scale_super")):
            if t.dtype != torch.float32 or not torch.isfinite(t).all() or not (t > 0).all():
                raise ValueError(f"d_row tensor {name} is not finite positive fp32")
            d_checked += 1
        elif name.endswith(".bias_corr"):
            if t.dtype != torch.float32 or not torch.isfinite(t).all():
                raise ValueError(f"bias_corr tensor {name} is not finite fp32")
            bc_checked += 1
        entries.append({
            "name": name,
            "shard": shard,
            "dtype": str(t.dtype).replace("torch.", ""),
            "shape": [int(x) for x in t.shape],
            "sha256": tensor_sha256(t),
        })
        suffix = next((s for s in Q_SUFFIXES if name.endswith(s)), None)
        if suffix is not None:
            base = name[: -len(suffix)]
            u_name = base + U_SUFFIXES[suffix]
            if base + D_SUFFIXES[suffix] not in weight_map or u_name not in weight_map:
                raise ValueError(f"{name} has no matching scale tensors in the index")
            verify_pack_unpack(t, handle(weight_map[u_name]).get_tensor(u_name))
            pairs += 1
        del t
    return {
        "schema": SCHEMA,
        "hash": HASH_RULE,
        "format_version": format_version,
        "tensor_count": len(entries),
        "verification": {
            "pack_unpack_pairs_checked": pairs,
            "pack_unpack_roundtrip_exact": True,
            "reference_decoder_agrees": True,
            "d_row_tensors_finite_positive": d_checked,
            "bias_corr_tensors_finite": bc_checked,
        },
        "tensors": entries,
    }


def write_manifest(model_dir: Path, weight_map: dict[str, str], format_version: str) -> dict:
    manifest = build_manifest(model_dir, weight_map, format_version)
    (model_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def verify_manifest(model_dir: str | Path, pack_unpack: bool = False) -> dict:
    """Recompute every digest and compare.  Raises ``ValueError`` listing what differs.

    The manifest and ``model.safetensors.index.json`` must name exactly the same tensors in
    the same shards.  ``pack_unpack=True`` also repeats the pack/unpack check.
    """
    root = Path(model_dir)
    manifest = json.loads((root / MANIFEST_NAME).read_text())
    if manifest.get("schema") != SCHEMA:
        raise ValueError(f"unknown manifest schema {manifest.get('schema')!r}")
    weight_map = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    listed = {e["name"]: e for e in manifest["tensors"]}
    problems = []
    if len(listed) != len(manifest["tensors"]) or manifest["tensor_count"] != len(listed):
        problems.append("duplicate or miscounted manifest entries")
    for name in sorted(set(weight_map) ^ set(listed)):
        problems.append(f"{name}: in {'index' if name in weight_map else 'manifest'} only")
    handles: dict[str, object] = {}
    for name, e in listed.items():
        shard = weight_map.get(name)
        if shard is None:
            continue
        if shard != e["shard"]:
            problems.append(f"{name}: index says shard {shard}, manifest says {e['shard']}")
        if shard not in handles:
            if len(handles) >= 2:
                handles.clear()
            handles[shard] = safe_open(str(root / shard), framework="pt", device="cpu")
        t = handles[shard].get_tensor(name)
        got = {"dtype": str(t.dtype).replace("torch.", ""), "shape": [int(x) for x in t.shape],
               "sha256": tensor_sha256(t)}
        for field, value in got.items():
            if value != e[field]:
                problems.append(f"{name}: {field} {value} != manifest {e[field]}")
    if pack_unpack:
        for name in sorted(weight_map):
            suffix = next((s for s in Q_SUFFIXES if name.endswith(s)), None)
            if suffix is None:
                continue
            u_name = name[: -len(suffix)] + U_SUFFIXES[suffix]
            with safe_open(str(root / weight_map[name]), framework="pt", device="cpu") as fq, \
                    safe_open(str(root / weight_map[u_name]), framework="pt", device="cpu") as fu:
                try:
                    verify_pack_unpack(fq.get_tensor(name), fu.get_tensor(u_name))
                except ValueError as err:
                    problems.append(f"{name}: {err}")
    if problems:
        raise ValueError(f"{len(problems)} manifest problems, first: {problems[:5]}")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir")
    ap.add_argument("--pack-unpack", action="store_true", help="also repeat the pack/unpack check")
    args = ap.parse_args(argv)
    try:
        manifest = verify_manifest(args.model_dir, pack_unpack=args.pack_unpack)
    except ValueError as err:
        print(f"FAIL: {err}", file=sys.stderr)
        return 1
    print(f"OK: {manifest['tensor_count']} tensors match {MANIFEST_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
