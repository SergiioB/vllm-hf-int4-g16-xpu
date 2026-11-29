"""``convert_hf_int4_g16.py --packed-from``: precomputed packed tensors in place of RTN, and when it must refuse."""
from __future__ import annotations

import json
import shutil

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from hf_int4_g16_xpu.converter import convert
from tiny_models import make_llama, write_rtn_as_packed


def _tensors(model_dir):
    wm = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for key, shard in wm.items():
        with safe_open(str(model_dir / shard), "pt") as f:
            out[key] = f.get_tensor(key)
    return out


@pytest.fixture
def source(tmp_path):
    root, tensors = make_llama(tmp_path / "src", vocab=64)
    packed = write_rtn_as_packed(tmp_path / "packed", tensors, layers=2)
    return tmp_path, root, tensors, packed


def test_packed_export_equals_rtn_export_and_records_the_quantizer(source):
    tmp, src, _, packed = source
    convert(src, tmp / "rtn", device="cpu")
    convert(src, tmp / "pk", device="cpu", packed_from=packed)
    rtn, pk = _tensors(tmp / "rtn"), _tensors(tmp / "pk")
    assert rtn.keys() == pk.keys()
    assert all(torch.equal(rtn[k], pk[k]) for k in rtn)
    qc = json.loads((tmp / "pk" / "quantization_config.json").read_text())
    assert qc["quantizer"] == "rtn_as_precomputed" and qc["format_version"] == "hf_int4_g16/1"
    assert "quantizer" not in json.loads((tmp / "rtn" / "quantization_config.json").read_text())


def test_a_changed_source_weight_is_refused(source):
    tmp, src, tensors, packed = source
    changed = dict(tensors)
    key = "model.layers.1.mlp.down_proj.weight"
    changed[key] = (tensors[key].float() * 1.05).bfloat16()
    assert not torch.equal(changed[key], tensors[key])
    other = tmp / "src-changed"
    other.mkdir()
    save_file(changed, str(other / "model.safetensors"))
    for name in ("config.json", "model.safetensors.index.json"):
        shutil.copy(src / name, other / name)
    with pytest.raises(ValueError, match=r"model\.layers\.1\.mlp\.down_proj: source weight sha256"):
        convert(other, tmp / "bad", device="cpu", packed_from=packed)


def test_a_missing_layer_file_is_refused(source):
    tmp, src, _, packed = source
    (packed / "layer_01.safetensors").unlink()
    with pytest.raises(ValueError, match="no precomputed packed tensors for model.layers.1"):
        convert(src, tmp / "bad", device="cpu", packed_from=packed)


def test_packed_tensors_the_source_does_not_use_are_refused(source):
    tmp, src, tensors, packed = source
    extra = tmp / "extra"
    shutil.copytree(packed, extra)
    ghost = write_rtn_as_packed(
        tmp / "ghost", {k.replace(".layers.0.", ".layers.2."): v for k, v in tensors.items() if ".layers.0." in k},
        layers=[2])
    shutil.copy(ghost / "layer_02.safetensors", extra / "layer_02.safetensors")
    with pytest.raises(ValueError, match="precomputed packed modules were not used"):
        convert(src, tmp / "bad", device="cpu", packed_from=extra)


def test_a_wrong_had_seed_is_refused(source):
    tmp, src, _, packed = source
    path = packed / "layer_00.safetensors"
    tensors = load_file(str(path))
    with safe_open(str(path), "pt") as f:
        meta = dict(f.metadata())
    meta["had_seed"] = "7"
    save_file(tensors, str(path), metadata=meta)
    with pytest.raises(ValueError, match="had_seed"):
        convert(src, tmp / "bad", device="cpu", packed_from=packed)


def test_a_layer_without_source_digest_or_scale_tensor_is_refused(source):
    tmp, src, _, packed = source
    path = packed / "layer_00.safetensors"
    tensors = load_file(str(path))
    with safe_open(str(path), "pt") as f:
        meta = dict(f.metadata())
    no_sha = {k: v for k, v in meta.items() if k != "model.layers.0.mlp.up_proj.src_sha256"}
    save_file(tensors, str(path), metadata=no_sha)
    with pytest.raises(ValueError, match="no src_sha256 metadata for model.layers.0.mlp.up_proj"):
        convert(src, tmp / "bad", device="cpu", packed_from=packed)
    del tensors["model.layers.0.mlp.up_proj.d_row"]
    save_file(tensors, str(path), metadata=meta)
    with pytest.raises(ValueError, match=r"mlp\.up_proj has q_pack but no \['d_row'\]"):
        convert(src, tmp / "bad2", device="cpu", packed_from=packed)


def test_packed_from_cannot_be_combined_with_biascorr(source):
    tmp, src, _, packed = source
    with pytest.raises(ValueError, match="BiasCorr is not supported"):
        convert(src, tmp / "bad", device="cpu", packed_from=packed, biascorr_scope="shared_only")


def test_a_wrong_shape_in_the_packed_file_is_refused(source):
    tmp, src, _, packed = source
    path = packed / "layer_00.safetensors"
    tensors = load_file(str(path))
    with safe_open(str(path), "pt") as f:
        meta = dict(f.metadata())
    key = "model.layers.0.mlp.gate_proj.d_row"
    tensors[key] = tensors[key][:-16].contiguous()
    save_file(tensors, str(path), metadata=meta)
    with pytest.raises(ValueError, match=r"gate_proj\.d_row"):
        convert(src, tmp / "bad", device="cpu", packed_from=packed)
