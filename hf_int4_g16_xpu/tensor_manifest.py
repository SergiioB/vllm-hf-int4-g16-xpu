"""Per-tensor SHA-256 manifest of an exported HF-INT4-G16 checkpoint.

``convert_hf_int4_g16.py`` writes ``tensor_sha256_manifest.json`` next to the shards, schema
``hf_int4_g16_tensor_sha256/1``.  ``tensors`` is a list; each entry holds the tensor name, its
shard file, the safetensors dtype name (``BF16``, ``F32``, ``I16``, ``I32``), shape, ``numel``,
``payload_nbytes`` and the SHA-256 of the raw tensor bytes (C order, little endian, no safetensors
header).  ``files`` maps the relative path of every other file in the checkpoint folder (config,
quantization config, index, tokenizer, chat template) to its SHA-256 and size, so a changed
``had_seed`` or tokenizer is detected too.  The manifest itself and the conversion report (which
embeds a summary of the manifest) are the only files left out.

``tools/eval-diff/verify_public_hf_checkpoint.py`` in the inference cookbook reads the same schema
without torch and independently of shard boundaries.  Anyone who rebuilds the checkpoint can
compare these digests with the published ones::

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

from .format import (
    pack_native_words,
    pack_xebit3_words,
    unpack_hf_int4_reference,
    unpack_native_words,
    unpack_xebit3_reference,
    unpack_xebit3_words,
)

MANIFEST_NAME = "tensor_sha256_manifest.json"
SCHEMA = "hf_int4_g16_tensor_sha256/1"
HASH_RULE = "sha256 of the raw tensor bytes, C order, little endian, without the safetensors header"
# Not listed under ``files``: the manifest cannot contain its own digest, and the report embeds the manifest summary.
FILES_EXCLUDED = (MANIFEST_NAME, "hf_int4_g16_conversion_report.json")
REQUIRED_TENSOR_FIELDS = ("name", "dtype", "shape", "numel", "payload_nbytes", "sha256")
# Both suffix sets name the same three roles: dense linears and routed experts.
Q_SUFFIXES = (".q_pack", ".qweight")
U_SUFFIXES = {".q_pack": ".u_pack", ".qweight": ".scales"}
D_SUFFIXES = {".q_pack": ".d_row", ".qweight": ".scale_super"}


def safetensors_dtype_name(dtype: torch.dtype) -> str:
    return {
        torch.bfloat16: "BF16",
        torch.float16: "F16",
        torch.float32: "F32",
        torch.float64: "F64",
        torch.int8: "I8",
        torch.int16: "I16",
        torch.int32: "I32",
        torch.int64: "I64",
        torch.uint8: "U8",
    }.get(dtype, str(dtype).replace("torch.", "").upper())


def tensor_row(name: str, shard: str, t: torch.Tensor) -> dict:
    """The manifest row of one tensor: identity, layout and payload digest."""
    return {
        "name": name,
        "shard": shard,
        "dtype": safetensors_dtype_name(t.dtype),
        "shape": [int(x) for x in t.shape],
        "numel": int(t.numel()),
        "payload_nbytes": int(t.numel() * t.element_size()),
        "sha256": tensor_sha256(t),
    }


def _sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def _unsafe_name(name: object) -> bool:
    return (not isinstance(name, str) or not name or name.startswith("/") or "\\" in name
            or any(part in ("", ".", "..") for part in name.split("/")))


def nonweight_files(model_dir: Path) -> list[str]:
    """Relative paths of every file in the checkpoint folder that is neither a shard nor excluded."""
    found = []
    for path in sorted(model_dir.rglob("*")):
        rel = path.relative_to(model_dir).as_posix()
        if path.is_symlink():
            raise ValueError(f"{rel}: symbolic links are not allowed in a checkpoint folder")
        if path.is_file() and path.suffix != ".safetensors" and rel not in FILES_EXCLUDED:
            found.append(rel)
    return found


def tensor_sha256(t: torch.Tensor) -> str:
    """SHA-256 of the exact bytes of ``t``.  Works for bfloat16, which numpy has no dtype for."""
    flat = t.detach().cpu().contiguous().reshape(-1)
    return hashlib.sha256(flat.view(torch.uint8).numpy()).hexdigest()


def packed_sha256(q_pack: torch.Tensor, u_pack: torch.Tensor, d_row: torch.Tensor) -> str:
    """SHA-256 over the raw bytes of ``q_pack``, ``u_pack`` and ``d_row``, in that order.

    ``gptq_family`` stores it as ``<prefix>.packed_sha256`` and ``PackedSource.take`` recomputes it,
    so an edited layer file cannot pair with untouched metadata.
    """
    h = hashlib.sha256()
    for t in (q_pack, u_pack, d_row):
        h.update(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()


def verify_pack_unpack(q_pack: torch.Tensor, u_pack: torch.Tensor, chunk_cols: int = 1024) -> None:
    """Raise ``ValueError`` unless the packed bits survive unpack and repack, and two decoders agree.

    Supports both XeBit4 (``q_pack.shape[0] == u_pack.shape[0] * 8``) and XeBit3
    (``q_pack.shape[0] == u_pack.shape[0] * 6``); any other ratio fails closed.
    Columns are processed in chunks so a 22k-wide layer needs little host memory.
    """
    q_rows, n = q_pack.shape
    u_rows, un = u_pack.shape
    if un != n or u_rows <= 0:
        raise ValueError(f"packed shape mismatch q={tuple(q_pack.shape)} u={tuple(u_pack.shape)}")
    k = u_rows * 64
    if q_rows == u_rows * 8:
        bits = 4
    elif q_rows == u_rows * 6:
        bits = 3
    else:
        raise ValueError(
            f"unsupported packed row ratio q={tuple(q_pack.shape)} u={tuple(u_pack.shape)} "
            "(expected q_rows == 8*u_rows for XeBit4 or 6*u_rows for XeBit3)"
        )
    for n0 in range(0, n, chunk_cols):
        n1 = min(n0 + chunk_cols, n)
        q_chunk = q_pack[:, n0:n1].contiguous()
        u_chunk = u_pack[:, n0:n1].contiguous()
        if bits == 4:
            q_off, u_minus1 = unpack_native_words(q_chunk, u_chunk)
            q2, u2 = pack_native_words(q_off, u_minus1)
            ref = unpack_hf_int4_reference(q_chunk, u_chunk)
            zero_pt = 8
        else:
            q_off, u_minus1 = unpack_xebit3_words(q_chunk, u_chunk)
            q2, u2 = pack_xebit3_words(q_off, u_minus1)
            ref = unpack_xebit3_reference(q_chunk, u_chunk)
            zero_pt = 4
        if not (torch.equal(q2, q_chunk) and torch.equal(u2, u_chunk)):
            raise ValueError(f"pack(unpack(.)) changed the bits in columns {n0}:{n1}")
        scale = (u_minus1.to(torch.int16) + 1).repeat_interleave(16, dim=1)
        want = ((q_off.to(torch.int16) - zero_pt) * scale).to(torch.int8)
        if scale.shape[1] != k or not torch.equal(ref, want):
            raise ValueError(f"the two unpack implementations disagree in columns {n0}:{n1}")


def build_manifest(model_dir: Path, weight_map: dict[str, str], format_version: str) -> dict:
    """Hash every tensor in the written shards and every other file, and run the pack/unpack and ``d_row`` checks.

    Reads the files on disk, so the digests describe what a user downloads; write the index and the config
    files first.  Raises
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
        entries.append(tensor_row(name, shard, t))
        suffix = next((s for s in Q_SUFFIXES if name.endswith(s)), None)
        if suffix is not None:
            base = name[: -len(suffix)]
            u_name = base + U_SUFFIXES[suffix]
            if base + D_SUFFIXES[suffix] not in weight_map or u_name not in weight_map:
                raise ValueError(f"{name} has no matching scale tensors in the index")
            verify_pack_unpack(t, handle(weight_map[u_name]).get_tensor(u_name))
            pairs += 1
        del t
    files = {}
    for rel in nonweight_files(model_dir):
        digest, size = _sha256_file(model_dir / rel)
        files[rel] = {"sha256": digest, "size_bytes": size}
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
        "files": files,
    }


def write_manifest(model_dir: Path, weight_map: dict[str, str], format_version: str) -> dict:
    manifest = build_manifest(model_dir, weight_map, format_version)
    (model_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def verify_manifest(model_dir: str | Path, pack_unpack: bool = False) -> dict:
    """Recompute every digest and compare.  Raises ``ValueError`` listing what differs.

    The manifest and ``model.safetensors.index.json`` must name exactly the same tensors in
    the same shards, and the manifest must list exactly the non-weight files present (the manifest
    and the conversion report excepted).  A manifest without a ``files`` section is refused.
    ``pack_unpack=True`` also repeats the pack/unpack check.
    """
    root = Path(model_dir)
    manifest = json.loads((root / MANIFEST_NAME).read_text())
    if manifest.get("schema") != SCHEMA:
        raise ValueError(f"unknown manifest schema {manifest.get('schema')!r}")
    weight_map = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    problems = []
    rows = manifest.get("tensors")
    if not isinstance(rows, list):
        raise ValueError("manifest tensors field is not the schema-required list")
    listed = {}
    for i, e in enumerate(rows):
        missing = [f for f in REQUIRED_TENSOR_FIELDS if not isinstance(e, dict) or f not in e]
        if missing:
            problems.append(f"tensor row {i} lacks fields {missing}")
        elif e["name"] in listed:
            problems.append(f"{e['name']}: listed twice")
        else:
            listed[e["name"]] = e
    if manifest.get("tensor_count") != len(listed):
        problems.append("duplicate or miscounted manifest entries")
    for name in sorted(set(weight_map) ^ set(listed)):
        problems.append(f"{name}: in {'index' if name in weight_map else 'manifest'} only")
    handles: dict[str, object] = {}
    for name, e in listed.items():
        shard = weight_map.get(name)
        if shard is None:
            continue
        if e.get("shard", shard) != shard:
            problems.append(f"{name}: index says shard {shard}, manifest says {e['shard']}")
        if shard not in handles:
            if len(handles) >= 2:
                handles.clear()
            handles[shard] = safe_open(str(root / shard), framework="pt", device="cpu")
        got = tensor_row(name, shard, handles[shard].get_tensor(name))
        for field in ("dtype", "shape", "numel", "payload_nbytes", "sha256"):
            if got[field] != e[field]:
                problems.append(f"{name}: {field} {got[field]} != manifest {e[field]}")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        problems.append("manifest has no non-empty files section: config, tokenizer and template bytes are not covered")
    else:
        present = set(nonweight_files(root))
        for rel in sorted(present - set(files)):
            problems.append(f"{rel}: file present but not in the manifest")
        for rel, want in sorted(files.items()):
            if _unsafe_name(rel):
                problems.append(f"unsafe file name in manifest: {rel!r}")
            elif not isinstance(want, dict) or not isinstance(want.get("sha256"), str):
                problems.append(f"{rel}: files entry lacks sha256")
            elif not (root / rel).is_file():
                problems.append(f"{rel}: listed file is missing")
            else:
                digest, size = _sha256_file(root / rel)
                if digest != want["sha256"]:
                    problems.append(f"{rel}: sha256 {digest} != manifest {want['sha256']}")
                elif want.get("size_bytes") not in (None, size):
                    problems.append(f"{rel}: size_bytes {size} != manifest {want['size_bytes']}")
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
