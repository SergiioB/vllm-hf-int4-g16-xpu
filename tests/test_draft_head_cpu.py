"""Reduced-vocabulary hf_int4_g16 draft lm_head: build, load, attach, and every refusal.  CPU only, no kernels.

A tiny head (vocab 4096, hidden 128) stands in for the 248,320 x 5120 head; the format, the digests and the checks
are the same.  The backend is the PyTorch reference, so a pass proves wiring and bytes, not kernel speed or
acceptance on the XPU.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from hf_int4_g16_xpu import draft_head as dh
from hf_int4_g16_xpu.format import HAD_SEED, quantize_pack_hf_int4

VOCAB, HIDDEN, KEEP = 4096, 128, 1536


def _lm_head(seed=0, vocab=VOCAB, hidden=HIDDEN):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(vocab, hidden, generator=g) * 0.5).bfloat16()


def _ids(seed=1, keep=KEEP, vocab=VOCAB):
    g = torch.Generator().manual_seed(seed)
    return sorted(torch.randperm(vocab, generator=g)[:keep].tolist())


def _sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    lm = _lm_head()
    ids = _ids()
    head = dh.build_reduced_head(lm, ids, chunk_rows=500)  # several chunks: the join must not matter
    path = tmp_path_factory.mktemp("head") / "head.safetensors"
    dh.save_reduced_head(head, path)
    return {"lm": lm, "ids": ids, "head": head, "path": path}


def _edited(built, tmp_path, tensors=None, meta=None, name="edited.safetensors"):
    data = load_file(str(built["path"]))
    with safe_open(str(built["path"]), "pt") as f:
        md = dict(f.metadata())
    if tensors:
        tensors(data)
    if meta:
        meta(md)
    path = tmp_path / name
    save_file(data, str(path), metadata=md)
    return path


def _resign_ids(data, md, new_ids):
    ids = torch.tensor(new_ids, dtype=torch.int64)
    data["lm_head.id_map"] = ids
    md["id_map_sha256"] = dh.id_map_sha256(ids)


def test_the_reduced_head_equals_the_full_head_quantization_sliced_by_id_map(built):
    full = quantize_pack_hf_int4(built["lm"], seed=HAD_SEED, device="cpu")
    ids = torch.tensor(built["ids"])
    head = built["head"]
    assert torch.equal(head.q_pack, full["q_pack"].index_select(1, ids))
    assert torch.equal(head.u_pack, full["u_pack"].index_select(1, ids))
    # CPU SGEMM reduction order in rotate_had_noperm can vary by 1-2 ULP across
    # batch/chunk sizes; match check_against_lm_head's tolerance on float32 d_row.
    assert torch.allclose(head.d_row, full["d_row"].index_select(0, ids), rtol=1e-6, atol=1e-7)
    assert head.rows == KEEP and head.hidden_size == HIDDEN


def test_bytes_per_draft_step_are_the_packed_tensors_only(built):
    head = built["head"]
    assert head.weight_bytes == (HIDDEN // 8) * KEEP * 4 + (HIDDEN // 64) * KEEP * 2 + KEEP * 4
    assert head.weight_bytes < KEEP * HIDDEN * 2 / 3.5  # the 3.76x of the 5120-wide head holds at any Had128 width
    # Qwen3.8-27B: 32,768 of 248,320 rows at hidden 5120 is 89,260,032 bytes per step
    assert (5120 // 8) * 32768 * 4 + (5120 // 64) * 32768 * 2 + 32768 * 4 == 89_260_032


def test_save_and_load_round_trip_with_the_recorded_metadata(built):
    loaded = dh.load_reduced_head(built["path"])
    for name in dh.TENSORS:
        assert torch.equal(getattr(loaded, name), getattr(built["head"], name))
    assert loaded.meta["variant"] == dh.VARIANT and loaded.meta["had_seed"] == str(HAD_SEED)
    assert loaded.meta["id_map_sha256"] == hashlib.sha256(torch.tensor(built["ids"]).numpy().tobytes()).hexdigest()
    assert json.loads(loaded.meta["fingerprint_rows"]) == dh.fingerprint_rows(VOCAB)


def test_the_targets_bf16_lm_head_is_only_read(built, tmp_path):
    lm = built["lm"].clone()
    before = _sha(lm)
    head = dh.build_reduced_head(lm, built["ids"])
    dh.check_against_lm_head(head, lm, full=True)
    dh.attach_reduced_head(lm, built["path"], backend="reference")
    assert _sha(lm) == before and lm.dtype == torch.bfloat16 and tuple(lm.shape) == (VOCAB, HIDDEN)


def test_attach_returns_logits_that_are_neg_inf_outside_id_map_and_map_back_to_full_ids(built):
    draft = dh.attach_reduced_head(built["lm"], built["path"], backend="reference")
    h = (torch.randn(5, HIDDEN, generator=torch.Generator().manual_seed(3)) * 2.0).bfloat16()
    out = draft(h).float()
    ids = torch.tensor(built["ids"])
    assert out.shape == (5, VOCAB)
    outside = torch.ones(VOCAB, dtype=torch.bool)
    outside[ids] = False
    assert bool(torch.isinf(out[:, outside]).all()) and bool((out[:, outside] < 0).all())
    ref = (h @ built["lm"].T).float()[:, ids]
    cos = torch.nn.functional.cosine_similarity(out[:, ids], ref, dim=1)
    assert float(cos.min()) > 0.98
    assert bool(torch.isin(out.argmax(1), ids).all())
    cand, values = draft.top_candidates(h, 16)
    assert cand.shape == (5, 16) and cand.dtype == torch.int64 and values.dtype == torch.float32
    assert bool(torch.isin(cand, ids).all())
    local = torch.topk(draft.reduced_logits(h), 16, dim=-1).indices
    assert torch.equal(cand, ids[local])


@pytest.mark.parametrize("backend", ["native", "triton"])
def test_a_kernel_backend_needs_an_xpu_tensor(built, backend):
    with pytest.raises(ValueError, match="needs an XPU tensor"):
        dh.attach_reduced_head(built["lm"], built["path"], backend=backend)
    with pytest.raises(ValueError, match="unknown backend"):
        dh.attach_reduced_head(built["lm"], built["path"], backend="cuda")


# ---------------------------------------------------------------------------
# Structure of the file
# ---------------------------------------------------------------------------
def test_an_unknown_or_missing_tensor_is_refused(built, tmp_path):
    extra = _edited(built, tmp_path, tensors=lambda d: d.update({"lm_head.bias": torch.zeros(3)}), name="extra.safetensors")
    with pytest.raises(ValueError, match="missing or unknown"):
        dh.load_reduced_head(extra)
    short = _edited(built, tmp_path, tensors=lambda d: d.pop("lm_head.u_pack"), name="short.safetensors")
    with pytest.raises(ValueError, match="missing or unknown"):
        dh.load_reduced_head(short)


@pytest.mark.parametrize("key", list(dh.REQUIRED_META))
def test_every_required_metadata_key_is_enforced(built, tmp_path, key):
    path = _edited(built, tmp_path, meta=lambda m: m.pop(key))
    with pytest.raises(ValueError, match="metadata is missing"):
        dh.load_reduced_head(path)


def test_a_different_hadamard_seed_is_refused(built, tmp_path):
    path = _edited(built, tmp_path, meta=lambda m: m.update({"had_seed": str(HAD_SEED + 1)}))
    with pytest.raises(ValueError, match="Hadamard seed"):
        dh.load_reduced_head(path)


def test_wrong_dtypes_and_shapes_are_refused(built, tmp_path):
    bad_dtype = _edited(built, tmp_path, tensors=lambda d: d.update({"lm_head.d_row": d["lm_head.d_row"].double()}), name="a.safetensors")
    with pytest.raises(ValueError, match="dtypes"):
        dh.load_reduced_head(bad_dtype)
    bad_shape = _edited(built, tmp_path, tensors=lambda d: d.update({"lm_head.d_row": d["lm_head.d_row"][:-1]}), name="b.safetensors")
    with pytest.raises(ValueError, match="shapes"):
        dh.load_reduced_head(bad_shape)
    bad_rows = _edited(built, tmp_path, meta=lambda m: m.update({"reduced_rows": str(KEEP + 1)}), name="c.safetensors")
    with pytest.raises(ValueError, match="shapes"):
        dh.load_reduced_head(bad_rows)
    bad_hidden = _edited(built, tmp_path, meta=lambda m: m.update({"hidden_size": "256"}), name="d.safetensors")
    with pytest.raises(ValueError, match="hidden_size"):
        dh.load_reduced_head(bad_hidden)


def test_an_artifact_without_the_optional_hidden_size_key_still_loads(built, tmp_path):
    path = _edited(built, tmp_path, meta=lambda m: m.pop("hidden_size"))
    assert dh.load_reduced_head(path).hidden_size == HIDDEN


def _swap(ids, i, new):
    out = list(ids)
    out[i] = new
    return out


@pytest.mark.parametrize("label,mutate", [
    ("unsorted", lambda ids: [ids[1], ids[0], *ids[2:]]),
    ("duplicate", lambda ids: [ids[0], ids[0], *ids[2:]]),
    ("out_of_range", lambda ids: [*ids[:-1], VOCAB + 5]),
    ("negative", lambda ids: [-1, *ids[1:]]),
    ("too_short", lambda ids: ids[:dh.MIN_ROWS - 1]),
])
def test_a_malformed_id_map_is_refused_even_when_its_digest_is_recomputed(built, tmp_path, label, mutate):
    new_ids = mutate(built["ids"])
    if label == "too_short":
        new_ids = new_ids  # N changes: shapes must refuse as well
    state = {}

    def tensors(d):
        state["d"] = d

    def meta(m):
        _resign_ids(state["d"], m, new_ids)

    path = _edited(built, tmp_path, tensors=tensors, meta=meta)
    with pytest.raises(ValueError, match="id_map|shapes"):
        dh.load_reduced_head(path)


def test_an_id_map_that_does_not_match_its_recorded_digest_is_refused(built, tmp_path):
    new_ids = _swap(built["ids"], 7, built["ids"][7] + 1 if built["ids"][7] + 1 not in built["ids"] else built["ids"][7] - 1)
    path = _edited(built, tmp_path, tensors=lambda d: d.update({"lm_head.id_map": torch.tensor(sorted(new_ids))}))
    with pytest.raises(ValueError, match="recorded sha256"):
        dh.load_reduced_head(path)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_a_non_positive_or_non_finite_d_row_is_refused(built, tmp_path, bad):
    def tensors(d):
        d["lm_head.d_row"] = d["lm_head.d_row"].clone()
        d["lm_head.d_row"][5] = bad

    with pytest.raises(ValueError, match="finite and positive"):
        dh.load_reduced_head(_edited(built, tmp_path, tensors=tensors))


# ---------------------------------------------------------------------------
# The artifact against the live head
# ---------------------------------------------------------------------------
def test_a_head_built_from_another_lm_head_is_refused(built):
    other = _lm_head(seed=99)
    with pytest.raises(ValueError, match="different lm_head"):
        dh.check_against_lm_head(built["head"], other)


def test_a_changed_fingerprint_row_of_the_live_head_is_refused(built):
    lm = built["lm"].clone()
    lm[dh.fingerprint_rows(VOCAB)[3], 0] += 1
    with pytest.raises(ValueError, match="different lm_head"):
        dh.check_against_lm_head(built["head"], lm)


def test_a_live_head_of_another_shape_is_refused(built):
    with pytest.raises(ValueError, match="does not match the artifact's vocab"):
        dh.check_against_lm_head(built["head"], _lm_head(vocab=VOCAB + 1))
    with pytest.raises(ValueError, match="does not match the artifact's vocab"):
        dh.check_against_lm_head(built["head"], _lm_head(hidden=256))
    with pytest.raises(ValueError, match="BF16 or FP16"):
        dh.check_against_lm_head(built["head"], built["lm"].float())


def test_reduced_rows_that_differ_from_the_live_rows_id_map_names_are_refused(built, tmp_path):
    # id_map entry 0 replaced by an unused id, digest re-signed: sorted, unique, in range, but another row
    ids = built["ids"]
    unused = next(i for i in range(ids[0]) if i not in ids) if ids[0] > 0 else None
    if unused is None:
        pytest.skip("id 0 is in the map")
    state = {}
    path = _edited(built, tmp_path, tensors=lambda d: state.update(d=d),
                   meta=lambda m: _resign_ids(state["d"], m, _swap(ids, 0, unused)))
    with pytest.raises(ValueError, match="differ from the live lm_head rows named by id_map"):
        dh.check_against_lm_head(dh.load_reduced_head(path), built["lm"])


def test_an_edited_packed_column_at_a_fingerprinted_row_is_refused(built):
    head = built["head"]
    col = json.loads(head.meta["reduced_fingerprint_rows"])[2]
    q = head.q_pack.clone()
    q[0, col] ^= 1
    edited = dh.ReducedHead(q, head.u_pack, head.d_row, head.id_map, head.meta)
    with pytest.raises(ValueError, match="packed columns differ"):
        dh.check_against_lm_head(edited, built["lm"])


def test_full_check_finds_an_edit_the_fingerprint_rows_do_not_cover(built):
    head = built["head"]
    covered = set(json.loads(head.meta["reduced_fingerprint_rows"]))
    col = next(c for c in range(5, KEEP) if c not in covered)
    q = head.q_pack.clone()
    q[1, col] ^= 1
    edited = dh.ReducedHead(q, head.u_pack, head.d_row, head.id_map, head.meta)
    dh.check_against_lm_head(edited, built["lm"])  # the quick check samples rows: it cannot see this one
    with pytest.raises(ValueError, match="packed columns differ"):
        dh.check_against_lm_head(edited, built["lm"], full=True)


def test_full_check_finds_a_swapped_id_map_entry_the_fingerprint_rows_do_not_cover(built, tmp_path):
    ids = built["ids"]
    covered = set(json.loads(built["head"].meta["reduced_fingerprint_rows"]))
    i = next(i for i in range(5, KEEP - 1) if i not in covered and ids[i + 1] - ids[i] > 2)
    state = {}
    path = _edited(built, tmp_path, tensors=lambda d: state.update(d=d),
                   meta=lambda m: _resign_ids(state["d"], m, _swap(ids, i, ids[i] + 1)))
    edited = dh.load_reduced_head(path)
    dh.check_against_lm_head(edited, built["lm"])  # sorted, unique, digest valid, rows sampled elsewhere: passes
    with pytest.raises(ValueError, match="differ from the live lm_head rows|packed columns differ"):
        dh.check_against_lm_head(edited, built["lm"], full=True)


def test_out_of_range_fingerprint_rows_in_the_metadata_are_refused(built, tmp_path):
    path = _edited(built, tmp_path, meta=lambda m: m.update({"fingerprint_rows": json.dumps([0, VOCAB])}))
    with pytest.raises(ValueError, match="fingerprint_rows"):
        dh.check_against_lm_head(dh.load_reduced_head(path), built["lm"])
    path = _edited(built, tmp_path, meta=lambda m: m.update({"reduced_fingerprint_rows": "not json"}), name="e.safetensors")
    with pytest.raises(ValueError, match="reduced_fingerprint_rows"):
        dh.check_against_lm_head(dh.load_reduced_head(path), built["lm"])


def test_scaled_scales_are_caught_by_the_fresh_quantization_compare(built, tmp_path):
    # structurally valid (finite, positive) but every row scale doubled: logits would be 2x off
    path = _edited(built, tmp_path, tensors=lambda d: d.update({"lm_head.d_row": d["lm_head.d_row"] * 2}))
    with pytest.raises(ValueError, match="packed columns differ"):
        dh.attach_reduced_head(built["lm"], path, backend="reference")


def test_the_probe_refuses_a_head_whose_logits_do_not_match_the_rows(built):
    with pytest.raises(ValueError, match="min row cosine"):
        dh.attach_reduced_head(built["lm"], built["path"], backend="reference", min_cosine=1.01)


def test_an_fp32_lm_head_and_a_bad_id_list_are_refused_at_build():
    with pytest.raises(ValueError, match="BF16 or FP16"):
        dh.build_reduced_head(_lm_head().float(), _ids())
    with pytest.raises(ValueError, match="sorted unique ids"):
        dh.build_reduced_head(_lm_head(), _ids()[::-1])
    with pytest.raises(ValueError, match="sorted unique ids"):
        dh.build_reduced_head(_lm_head(), _ids(keep=dh.MIN_ROWS - 1))
    with pytest.raises(ValueError, match="K must be a multiple"):
        dh.build_reduced_head(_lm_head(hidden=100), _ids())


# ---------------------------------------------------------------------------
# CLI and checkpoint reading
# ---------------------------------------------------------------------------
def _checkpoint(root: Path, lm, tied=False):
    root.mkdir(parents=True)
    name = "model.embed_tokens.weight" if tied else "lm_head.weight"
    save_file({name: lm, "model.norm.weight": torch.ones(HIDDEN).bfloat16()}, str(root / "model.safetensors"))
    (root / "config.json").write_text(json.dumps({"tie_word_embeddings": tied}))
    return root


def test_cli_builds_then_verifies_and_refuses_another_checkpoint(built, tmp_path, capsys):
    model = _checkpoint(tmp_path / "m", built["lm"])
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("\n".join(str(i) for i in built["ids"]))
    out = tmp_path / "out.safetensors"
    assert dh.main(["build", "--model-dir", str(model), "--vocab-file", str(vocab_file), "--out", str(out)]) == 0
    assert "wrote" in capsys.readouterr().out
    loaded = dh.load_reduced_head(out)
    for name in ("q_pack", "u_pack", "id_map"):
        assert torch.equal(getattr(loaded, name), getattr(built["head"], name))
    assert torch.allclose(loaded.d_row, built["head"].d_row, rtol=1e-6, atol=1e-7)
    assert dh.main(["verify", "--artifact", str(out), "--model-dir", str(model)]) == 0
    assert dh.main(["verify", "--artifact", str(out), "--model-dir", str(model), "--full", "--no-probe"]) == 0
    other = _checkpoint(tmp_path / "other", _lm_head(seed=77))
    with pytest.raises(ValueError, match="different lm_head"):
        dh.main(["verify", "--artifact", str(out), "--model-dir", str(other)])


def test_cli_refuses_a_bad_vocab_file(built, tmp_path):
    model = _checkpoint(tmp_path / "m", built["lm"])
    for label, text in (("dup", " ".join(["5"] * 2000)), ("words", "a b c"), ("range", " ".join(str(i) for i in range(3000, 5000)))):
        vocab_file = tmp_path / f"{label}.txt"
        vocab_file.write_text(text)
        with pytest.raises(ValueError, match="vocab|sorted unique|integer"):
            dh.main(["build", "--model-dir", str(model), "--vocab-file", str(vocab_file), "--out", str(tmp_path / "x.st")])
        assert not (tmp_path / "x.st").exists()


def test_a_tied_embedding_is_the_head_only_when_the_config_says_so(built, tmp_path):
    tied = _checkpoint(tmp_path / "tied", built["lm"], tied=True)
    assert torch.equal(dh.read_lm_head_tensor(tied), built["lm"])
    untied = tmp_path / "untied"
    _checkpoint(untied, built["lm"], tied=True)
    (untied / "config.json").write_text(json.dumps({"tie_word_embeddings": False}))
    with pytest.raises(ValueError, match="no lm_head.weight"):
        dh.read_lm_head_tensor(untied)
    assert torch.equal(dh.read_lm_head_tensor(untied, "model.embed_tokens.weight"), built["lm"])
    with pytest.raises(ValueError, match="not in the checkpoint"):
        dh.read_lm_head_tensor(untied, "nope.weight")
