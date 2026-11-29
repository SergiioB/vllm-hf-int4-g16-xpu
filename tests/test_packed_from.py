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


def _rewrite(path, tensors=None, meta_edit=None):
    """Save the layer file again with edited tensors and/or string metadata."""
    data = load_file(str(path))
    with safe_open(str(path), "pt") as f:
        meta = dict(f.metadata())
    if tensors:
        data.update(tensors)
    if meta_edit:
        meta_edit(meta)
    save_file(data, str(path), metadata=meta)


def test_edited_packed_bytes_with_untouched_metadata_are_refused(source):
    tmp, src, _, packed = source
    path = packed / "layer_01.safetensors"
    key = "model.layers.1.mlp.down_proj"
    q = load_file(str(path))[key + ".q_pack"].clone()
    q[0, 0] ^= 1
    _rewrite(path, {key + ".q_pack": q})
    with pytest.raises(ValueError, match=r"model\.layers\.1\.mlp\.down_proj: packed tensors sha256"):
        convert(src, tmp / "bad", device="cpu", packed_from=packed)
    assert not (tmp / "bad").exists()


def test_each_packed_tensor_is_covered_by_the_digest(source):
    tmp, src, _, packed = source
    path = packed / "layer_00.safetensors"
    key = "model.layers.0.self_attn.k_proj"
    good = load_file(str(path))
    for role in ("u_pack", "d_row"):
        edited = good[f"{key}.{role}"].clone()
        edited.view(torch.uint8)[0] ^= 1
        _rewrite(path, {f"{key}.{role}": edited})
        with pytest.raises(ValueError, match=r"k_proj: packed tensors sha256"):
            convert(src, tmp / f"bad-{role}", device="cpu", packed_from=packed)
        _rewrite(path, {f"{key}.{role}": good[f"{key}.{role}"]})
    convert(src, tmp / "ok", device="cpu", packed_from=packed)


def test_a_symlinked_layer_file_is_refused(source):
    tmp, src, _, packed = source
    outside = tmp / "elsewhere.safetensors"
    shutil.copy(packed / "layer_01.safetensors", outside)
    (packed / "layer_01.safetensors").unlink()
    (packed / "layer_01.safetensors").symlink_to(outside)
    with pytest.raises(ValueError, match=r"layer_01\.safetensors: symbolic links are not accepted"):
        convert(src, tmp / "bad", device="cpu", packed_from=packed)


@pytest.mark.parametrize("value", [None, "hf_int4_g16/2", "hf_int4_g16/0"])
def test_a_missing_or_foreign_format_version_is_refused(source, value):
    tmp, src, _, packed = source

    def edit(meta):
        if value is None:
            del meta["format_version"]
        else:
            meta["format_version"] = value
    _rewrite(packed / "layer_00.safetensors", meta_edit=edit)
    with pytest.raises(ValueError, match="format_version"):
        convert(src, tmp / "bad", device="cpu", packed_from=packed)


def test_a_missing_had_block_or_packed_digest_is_refused(source):
    tmp, src, _, packed = source
    path = packed / "layer_00.safetensors"
    for field in ("had_block", "packed_sha256"):
        _rewrite(path, meta_edit=lambda m, f=field: m.pop(f"model.layers.0.mlp.up_proj.{f}"))
        with pytest.raises(ValueError, match=rf"no {field} metadata for model\.layers\.0\.mlp\.up_proj"):
            convert(src, tmp / f"bad-{field}", device="cpu", packed_from=packed)
        _rewrite(path, meta_edit=lambda m, f=field: m.update({f"model.layers.0.mlp.up_proj.{f}": "x"}))


def test_a_had_block_that_differs_from_the_weights_is_refused(source):
    tmp, src, _, packed = source
    _rewrite(packed / "layer_00.safetensors",
             meta_edit=lambda m: m.update({"model.layers.0.mlp.down_proj.had_block": "64"}))
    with pytest.raises(ValueError, match=r"down_proj: packed had_block '64' != the weight's Had128"):
        convert(src, tmp / "bad", device="cpu", packed_from=packed)
