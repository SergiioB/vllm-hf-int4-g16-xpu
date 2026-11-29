"""``tensor_sha256_manifest.json``: written by the converter, checked by ``python -m hf_int4_g16_xpu.tensor_manifest``."""
from __future__ import annotations

import hashlib
import json
import math
import struct

import pytest
import torch

from hf_int4_g16_xpu import tensor_manifest as tm
from hf_int4_g16_xpu.converter import convert
from hf_int4_g16_xpu.format import pack_native_words, quantize_pack_hf_int4, unpack_native_words
from tiny_models import make_llama


def raw_tensor_sha256(path, name):
    """SHA-256 of one tensor's bytes read straight from the safetensors file, without torch."""
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
        begin, end = header[name]["data_offsets"]
        f.seek(8 + header_len + begin)
        return hashlib.sha256(f.read(end - begin)).hexdigest(), 8 + header_len + begin


@pytest.fixture
def exported(tmp_path):
    src, _ = make_llama(tmp_path / "src", vocab=64)
    out = tmp_path / "out"
    report = convert(src, out, device="cpu", max_shard_bytes=300 * 1024)  # several shards
    return out, report


def test_manifest_lists_every_tensor_with_a_digest_that_matches_the_file_bytes(exported):
    out, _ = exported
    manifest = json.loads((out / tm.MANIFEST_NAME).read_text())
    index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert manifest["schema"] == tm.SCHEMA and manifest["format_version"] == "hf_int4_g16/1"
    assert {e["name"] for e in manifest["tensors"]} == set(index) and manifest["tensor_count"] == len(index)
    assert len({e["shard"] for e in manifest["tensors"]}) > 1
    for e in manifest["tensors"]:
        assert e["shard"] == index[e["name"]]
        assert set(e) == {"name", "shard", "dtype", "shape", "numel", "payload_nbytes", "sha256"}
        assert raw_tensor_sha256(out / e["shard"], e["name"])[0] == e["sha256"], e["name"]
    dtypes = {e["name"].rsplit(".", 1)[-1]: e["dtype"] for e in manifest["tensors"]}
    assert dtypes["q_pack"] == "I32" and dtypes["u_pack"] == "I16" and dtypes["d_row"] == "F32"
    for e in manifest["tensors"]:  # the safetensors header is the second witness for the layout fields
        with open(out / e["shard"], "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            meta = json.loads(f.read(n))[e["name"]]
        begin, end = meta["data_offsets"]
        assert (meta["dtype"], meta["shape"], end - begin) == (e["dtype"], e["shape"], e["payload_nbytes"])
        assert e["numel"] == math.prod(e["shape"])


def test_manifest_covers_every_non_weight_file_with_the_unified_schema(exported):
    out, _ = exported
    manifest = json.loads((out / tm.MANIFEST_NAME).read_text())
    assert manifest["schema"] == "hf_int4_g16_tensor_sha256/1" and isinstance(manifest["tensors"], list)
    on_disk = {p.name for p in out.iterdir() if p.suffix != ".safetensors"}
    assert set(manifest["files"]) == on_disk - set(tm.FILES_EXCLUDED)
    assert {"config.json", "quantization_config.json", "model.safetensors.index.json"} <= set(manifest["files"])
    for name, entry in manifest["files"].items():
        data = (out / name).read_bytes()
        assert entry == {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}


def test_a_changed_config_or_tokenizer_an_added_file_and_a_missing_files_section_are_detected(exported):
    out, _ = exported
    for name in ("config.json", "quantization_config.json"):
        path = out / name
        good = path.read_bytes()
        path.write_bytes(good.replace(b"101", b"102", 1) if b"101" in good else good + b" ")
        with pytest.raises(ValueError, match=name.replace(".", r"\.") + ": sha256"):
            tm.verify_manifest(out)
        path.write_bytes(good)
    (out / "tokenizer_config.json").write_text("{}")
    with pytest.raises(ValueError, match="tokenizer_config.json: file present but not in the manifest"):
        tm.verify_manifest(out)
    (out / "tokenizer_config.json").unlink()
    path = out / tm.MANIFEST_NAME
    good = json.loads(path.read_text())
    del good["files"]
    path.write_text(json.dumps(good))
    with pytest.raises(ValueError, match="no non-empty files section"):
        tm.verify_manifest(out)


def test_manifest_records_the_checks_the_exporter_ran(exported):
    out, report = exported
    verification = json.loads((out / tm.MANIFEST_NAME).read_text())["verification"]
    assert verification == {
        "pack_unpack_pairs_checked": 14, "pack_unpack_roundtrip_exact": True,
        "reference_decoder_agrees": True, "d_row_tensors_finite_positive": 14, "bias_corr_tensors_finite": 0,
    }
    assert report["tensor_sha256_manifest"]["verification"] == verification
    assert report["tensor_sha256_manifest"]["tensor_count"] == report["reload_verified_tensors"]


def test_verify_accepts_the_untouched_checkpoint_and_the_cli_reports_it(exported, capsys):
    out, _ = exported
    assert tm.verify_manifest(out, pack_unpack=True)["tensor_count"] > 0
    assert tm.main([str(out), "--pack-unpack"]) == 0
    assert "OK:" in capsys.readouterr().out


def test_one_flipped_bit_in_a_shard_is_detected(exported, capsys):
    out, _ = exported
    entry = next(e for e in json.loads((out / tm.MANIFEST_NAME).read_text())["tensors"] if e["name"].endswith(".q_pack"))
    path = out / entry["shard"]
    _, offset = raw_tensor_sha256(path, entry["name"])
    data = bytearray(path.read_bytes())
    data[offset] ^= 0x01
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match=entry["name"].replace(".", r"\.") + ": sha256"):
        tm.verify_manifest(out)
    assert tm.main([str(out)]) == 1
    assert "FAIL" in capsys.readouterr().err


def test_an_edited_manifest_a_dropped_entry_and_an_extra_tensor_are_detected(exported):
    out, _ = exported
    path = out / tm.MANIFEST_NAME
    good = json.loads(path.read_text())

    edited = json.loads(json.dumps(good))
    edited["tensors"][3]["sha256"] = "0" * 64
    path.write_text(json.dumps(edited))
    with pytest.raises(ValueError, match="sha256"):
        tm.verify_manifest(out)

    dropped = json.loads(json.dumps(good))
    name = dropped["tensors"].pop(0)["name"]
    dropped["tensor_count"] -= 1
    path.write_text(json.dumps(dropped))
    with pytest.raises(ValueError, match=name.replace(".", r"\.") + ": in index only"):
        tm.verify_manifest(out)

    extra = json.loads(json.dumps(good))
    extra["tensors"].append({**good["tensors"][0], "name": "model.layers.9.fake.q_pack"})
    extra["tensor_count"] += 1
    path.write_text(json.dumps(extra))
    with pytest.raises(ValueError, match="fake.q_pack: in manifest only"):
        tm.verify_manifest(out)

    path.write_text(json.dumps(good))
    assert tm.verify_manifest(out)["tensor_count"] == good["tensor_count"]


def test_the_export_refuses_a_d_row_that_is_not_finite_positive(tmp_path):
    src, _ = make_llama(tmp_path / "src", vocab=64)

    def bad_quantize(w, seed, device):
        packed = quantize_pack_hf_int4(w, seed=seed, device=device)
        packed["d_row"][0] = 0.0
        return packed

    with pytest.raises(ValueError, match="d_row tensor .* is not finite positive fp32"):
        convert(src, tmp_path / "out", device="cpu", quantize_fn=bad_quantize)
    assert not (tmp_path / "out").exists()


def test_unpack_inverts_pack_for_every_bit_pattern():
    g = torch.Generator().manual_seed(5)
    q = torch.randint(0, 16, (48, 256), generator=g, dtype=torch.uint8)
    u = torch.randint(0, 16, (48, 16), generator=g, dtype=torch.uint8)
    q2, u2 = unpack_native_words(*pack_native_words(q, u))
    assert torch.equal(q, q2) and torch.equal(u, u2)
    qp = torch.randint(-(2**31), 2**31, (32, 48), generator=g, dtype=torch.int64).to(torch.int32)
    up = torch.randint(-(2**15), 2**15, (4, 48), generator=g, dtype=torch.int64).to(torch.int16)
    tm.verify_pack_unpack(qp, up, chunk_cols=16)  # any bits are legal packed words


def test_the_pack_unpack_check_fails_when_the_packer_changes_a_bit(monkeypatch):
    q = torch.randint(0, 16, (16, 256), generator=torch.Generator().manual_seed(1), dtype=torch.uint8)
    u = torch.randint(0, 16, (16, 16), generator=torch.Generator().manual_seed(2), dtype=torch.uint8)
    qp, up = pack_native_words(q, u)
    real = tm.pack_native_words

    def flipped(*args):
        a, b = real(*args)
        a = a.clone()
        a[0, 0] ^= 1
        return a, b

    monkeypatch.setattr(tm, "pack_native_words", flipped)
    with pytest.raises(ValueError, match="changed the bits"):
        tm.verify_pack_unpack(qp, up)
