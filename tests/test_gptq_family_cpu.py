"""The Full-H GPTQ path end to end on tiny random models, CPU only.

corpus -> ``quantize_gptq`` (layer files + KL scoreboard) -> ``convert --packed-from`` -> tensor manifest.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pytest
import torch
from safetensors import safe_open

pytest.importorskip("transformers")
from hf_int4_g16_xpu import gptq_corpus, gptq_family, tensor_manifest
from hf_int4_g16_xpu.converter import convert
from tiny_models import PROJECTIONS, make_llama, make_qwen35

ARMS = ["BF16_reference", "RTN_W4A16", "V2_GPTQ_W4A16", "V2_GPTQ_W4A8"]


def sha_ids(rows):
    return hashlib.sha256(np.asarray(rows, dtype=np.int32).tobytes()).hexdigest()


def random_corpus(path, vocab):
    rng = np.random.default_rng(0)
    cal = rng.integers(0, vocab, (16, 512)).tolist()
    wt = rng.integers(0, vocab, (4, 512)).tolist()
    code = rng.integers(0, vocab, (4, 512)).tolist()
    torch.save({"cal_rows": cal, "wt_eval_rows": wt, "code_eval_rows": code,
                "meta": {"cal_sha256": sha_ids(cal), "wt_eval_sha256": sha_ids(wt), "code_eval_sha256": sha_ids(code),
                         "overlap_wt2_eval_6gram": 0, "overlap_code_eval_6gram": 0}}, path)
    return path


def quantize(src, stage, corpus):
    gptq_family.main(["--bf16-dir", str(src), "--stage-dir", str(stage), "--corpus", str(corpus), "--device", "cpu"])
    return stage / "v2_gptq_layers", json.loads((stage / "v2_gptq_kl.json").read_text())


def exported_tensors(out):
    wm = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    got = {}
    for key, shard in wm.items():
        with safe_open(str(out / shard), "pt") as f:
            got[key] = f.get_tensor(key)
    return got


def check_scoreboard(res):
    for arm in ARMS:
        for dom in ("wt2", "code"):
            assert all(math.isfinite(v) for v in res["results"][arm][dom].values())
    for dom in ("wt2", "code"):
        assert res["results"]["BF16_reference"][dom]["kl"] == 0.0
        rtn = res["results"]["RTN_W4A16"][dom]["kl"]
        gptq = res["results"]["V2_GPTQ_W4A16"][dom]["kl"]
        assert gptq < 0.6 * rtn, f"{dom}: GPTQ KL {gptq} is not clearly below RTN KL {rtn}"
        assert res["results"]["V2_GPTQ_W4A8"][dom]["kl"] < 1.3 * gptq


def test_llama_quantize_then_export_with_packed_from(tmp_path):
    src, tensors = make_llama(tmp_path / "bf16")
    corpus = random_corpus(tmp_path / "corpus.pt", 96)
    layers, res = quantize(src, tmp_path / "stage", corpus)
    check_scoreboard(res)
    assert res["meta"]["quantizer"] == "full_h_uncentered_gptq_v1" and res["meta"]["quantized_modules_count"] == 14
    assert res["meta"]["bf16_dir"] == "bf16"  # a folder name, never a path

    files = sorted(layers.glob("*.safetensors"))
    assert len(files) == 2
    for f in files:
        with safe_open(str(f), "pt") as h:
            meta = h.metadata()
            assert meta["had_seed"] == "101" and meta["quantizer"] == "full_h_uncentered_gptq_v1"
            assert sum(k.endswith(".src_sha256") for k in meta) == len(PROJECTIONS)
            for prefix_key in (k for k in h.keys() if k.endswith(".q_pack")):
                prefix = prefix_key[: -len(".q_pack")]
                assert meta[prefix + ".src_sha256"] == tensor_manifest.tensor_sha256(tensors[prefix + ".weight"])

    out = tmp_path / "export"
    report = convert(src, out, device="cpu", packed_from=layers)
    exported = exported_tensors(out)
    equal = 0
    for f in files:
        with safe_open(str(f), "pt") as h:
            for key in h.keys():
                assert torch.equal(h.get_tensor(key), exported[key]), key
                equal += 1
    assert equal == 42
    qc = json.loads((out / "quantization_config.json").read_text())
    assert qc["quantizer"] == "full_h_uncentered_gptq_v1" and qc["format_version"] == "hf_int4_g16/1"
    assert report["tensor_sha256_manifest"]["verification"]["pack_unpack_pairs_checked"] == 14
    assert tensor_manifest.verify_manifest(out, pack_unpack=True)["tensor_count"] == len(exported)


def test_tiny_llama_scoreboard_is_pinned(tmp_path):
    """Pins the solver's math.  These KL values come from the research script v2_gptq_family.py on the same
    inputs and were identical (8 decimals) on torch 2.13 / Python 3.14 and torch 2.14 / Python 3.12.  A change
    in damping, block size, group choice or rotation moves them by far more than the 2% allowed here."""
    src, _ = make_llama(tmp_path / "bf16")
    _, res = quantize(src, tmp_path / "stage", random_corpus(tmp_path / "corpus.pt", 96))
    got = {arm: (res["results"][arm]["wt2"]["kl"], res["results"][arm]["code"]["kl"]) for arm in ARMS}
    want = {"BF16_reference": (0.0, 0.0), "RTN_W4A16": (0.03988847, 0.03841171),
            "V2_GPTQ_W4A16": (0.01070507, 0.010756), "V2_GPTQ_W4A8": (0.01112157, 0.01117251)}
    assert got["BF16_reference"] == (0.0, 0.0)
    for arm in ARMS[1:]:
        assert got[arm] == pytest.approx(want[arm], rel=0.02), arm


def test_resume_file_loads_and_gives_the_same_scoreboard(tmp_path):
    src, _ = make_llama(tmp_path / "bf16")
    corpus = random_corpus(tmp_path / "corpus.pt", 96)
    layers, first = quantize(src, tmp_path / "stage", corpus)
    before = {f.name: f.read_bytes() for f in layers.glob("*.safetensors")}
    _, second = quantize(src, tmp_path / "stage", corpus)  # the resume file says all layers are done
    assert first["results"] == second["results"]
    assert before == {f.name: f.read_bytes() for f in layers.glob("*.safetensors")}


def test_quantize_refuses_a_corpus_whose_digest_does_not_match(tmp_path):
    src, _ = make_llama(tmp_path / "bf16")
    corpus = random_corpus(tmp_path / "corpus.pt", 96)
    data = torch.load(corpus, weights_only=True)
    data["cal_rows"][0][0] = (data["cal_rows"][0][0] + 1) % 96
    torch.save(data, corpus)
    with pytest.raises(AssertionError):
        quantize(src, tmp_path / "stage", corpus)


def test_qwen35_gdn_hybrid_quantizes_all_three_layer_kinds(tmp_path):
    src, _ = make_qwen35(tmp_path / "bf16")
    corpus = random_corpus(tmp_path / "corpus.pt", 96)
    layers, res = quantize(src, tmp_path / "stage", corpus)
    assert [v["type"] for v in res["layer_logs"].values()] == ["linear_attention"] * 3 + ["full_attention"]
    assert res["meta"]["quantized_modules_count"] == 31
    for arm in ARMS:
        assert all(math.isfinite(v) for dom in ("wt2", "code") for v in res["results"][arm][dom].values())
    assert res["results"]["V2_GPTQ_W4A16"]["wt2"]["kl"] < res["results"]["RTN_W4A16"]["wt2"]["kl"]
    out = tmp_path / "export"
    convert(src, out, device="cpu", packed_from=layers)
    assert tensor_manifest.verify_manifest(out)["tensor_count"] > 0


def test_the_hadamard_matrix_used_to_unrotate_is_the_format_one():
    from hf_int4_g16_xpu.format import make_had128, make_hadamard
    assert torch.equal(make_had128("cpu"), make_hadamard(128))
    h = torch.tensor([[1.0]])
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    assert torch.equal(make_had128("cpu"), h * (128.0 ** -0.5))  # the matrix the Exp 19 script built


def test_corpus_builder_to_quantizer_to_export(tmp_path, monkeypatch):
    """The path a stranger follows, on synthetic WikiText-2 parquet files and a tokenizer trained on the fly."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    rng = np.random.default_rng(3)

    def lines(n, per):  # random letter strings: a repeated 6-gram would be a bug, not luck
        return [" ".join("".join(chr(97 + int(c)) for c in rng.integers(0, 26, int(rng.integers(4, 9))))
                         for _ in range(per)) for _ in range(n)]

    wt2 = tmp_path / "wt2"
    wt2.mkdir()
    pq.write_table(pa.table({"text": lines(400, 60)}), str(wt2 / "train-00000-of-00001.parquet"))
    pq.write_table(pa.table({"text": lines(120, 60)}), str(wt2 / "test-00000-of-00001.parquet"))

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(vocab_size=800, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=["<pad>"])
    tok.train_from_iterator(lines(200, 60) + ["def f(x):\n    return x + 1\n" * 40], trainer)
    tok_dir = tmp_path / "tokenizer"
    PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>").save_pretrained(tok_dir)

    monkeypatch.setattr(gptq_corpus, "N_PER_DOMAIN", 8)
    corpus = tmp_path / "corpus.pt"
    gptq_corpus.main([str(tok_dir), str(corpus), "--wt2-dir", str(wt2)])
    data = torch.load(corpus, weights_only=True)
    assert len(data["cal_rows"]) == 16 and len(data["wt_eval_rows"]) == len(data["code_eval_rows"]) == 4
    assert data["meta"]["cal_sha256"] == sha_ids(data["cal_rows"])
    assert data["meta"]["tokenizer_dir"] == "tokenizer"
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        gptq_corpus.main([str(tok_dir), str(corpus), "--wt2-dir", str(wt2)])

    src, _ = make_llama(tmp_path / "bf16", vocab=800)
    layers, res = quantize(src, tmp_path / "stage", corpus)
    assert res["results"]["V2_GPTQ_W4A16"]["wt2"]["kl"] < res["results"]["RTN_W4A16"]["wt2"]["kl"]
    out = tmp_path / "export"
    convert(src, out, device="cpu", packed_from=layers)
    assert tensor_manifest.verify_manifest(out, pack_unpack=True)["tensor_count"] > 0
