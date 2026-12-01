"""Routed-MoE Full-H GPTQ, end to end on tiny random models, CPU only.

corpus -> ``quantize_gptq`` (layer files + KL scoreboard) -> ``convert --packed-from`` (``hf_int4_g16/2``) ->
tensor manifest -> the standalone public verifier.  Families: Gemma-4 text (Had128 + Had64, sliding/full
attention, ``attention_k_eq_v``, dense MLP next to the experts, tied embeddings, logit softcap), OLMoE (fused
experts) and Qwen3-MoE (one tensor per expert on disk).  Also the unit rules: per-expert Hessians, the cold-expert
rule, the Hadamard-block generalisation, the refusals of ``--packed-from`` and of resume.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

pytest.importorskip("transformers")
from hf_int4_g16_xpu import gptq_corpus, gptq_family, gptq_moe, tensor_manifest
from hf_int4_g16_xpu.converter import DEFAULT_SKIP, convert
from hf_int4_g16_xpu.format import (
    EXPERT_PROJECTIONS,
    EXPERT_TENSOR_SUFFIXES,
    HAD_SEED,
    quantize_pack_hf_int4,
    rotate_had_noperm,
    signs_for_k,
)
from tiny_models import MOE_EXPERTS, make_gemma4_moe, make_olmoe, make_qwen3_moe, make_qwen35_moe

ARMS = ["BF16_reference", "RTN_W4A16", "V2_GPTQ_W4A16", "V2_GPTQ_W4A8"]
VOCAB = 96
VERIFIER_CANDIDATES = [
    Path(__file__).resolve().parents[1] / "tools" / "verify_public_hf_checkpoint.py",
    Path.home() / "projects/intel-arc-pro-b70-inference-cookbook/tools/eval-diff/verify_public_hf_checkpoint.py",
]


def sha_ids(rows):
    return hashlib.sha256(np.asarray(rows, dtype=np.int32).tobytes()).hexdigest()


def random_corpus(path, vocab=VOCAB):
    rng = np.random.default_rng(0)
    cal = rng.integers(0, vocab, (16, 512)).tolist()
    wt = rng.integers(0, vocab, (4, 512)).tolist()
    code = rng.integers(0, vocab, (4, 512)).tolist()
    meta = {"cal_sha256": sha_ids(cal), "wt_eval_sha256": sha_ids(wt), "code_eval_sha256": sha_ids(code),
            "overlap_wt2_eval_6gram": 0, "overlap_code_eval_6gram": 0}
    torch.save({"cal_rows": cal, "wt_eval_rows": wt, "code_eval_rows": code, "meta": meta}, path)
    return path


def random_chat_eval(path, n_rows=8, vocab=VOCAB, rows=None):
    """A standalone chat eval file in the format ``build_gptq_corpus.py --chat-prompts`` writes."""
    rows = rows or np.random.default_rng(1).integers(0, vocab, (n_rows, 512)).tolist()
    torch.save({"ood_chat_eval_rows": rows, "meta": {"ood_chat_eval_sha256": sha_ids(rows), "n_rows": len(rows)}}, path)
    return path


def quantize(src, stage, corpus, *extra):
    gptq_family.main(["--bf16-dir", str(src), "--stage-dir", str(stage), "--corpus", str(corpus), "--device", "cpu",
                      *extra])
    return stage / "v2_gptq_layers", json.loads((stage / "v2_gptq_kl.json").read_text())


def read_tensors(model_dir):
    wm = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    got = {}
    for key, shard in wm.items():
        with safe_open(str(model_dir / shard), "pt") as f:
            got[key] = f.get_tensor(key)
    return got


def layer_file_contents(layers: Path):
    tensors, meta = {}, {}
    for path in sorted(layers.glob("*.safetensors")):
        with safe_open(str(path), "pt") as f:
            meta.update(f.metadata())
            tensors.update({k: f.get_tensor(k) for k in f.keys()})
    return tensors, meta


def layer0_routed_counts(src: Path, rows) -> list[int]:
    """Routed-token counts of every layer-0 expert, taken the way the quantizer takes them: BF16 layer 0 on the
    embedded calibration rows, position 0 of each sequence excluded."""
    from transformers import Gemma4TextConfig, Gemma4TextModel

    cfg = Gemma4TextConfig(**json.loads((src / "config.json").read_text())["text_config"])
    cfg._attn_implementation = "sdpa"
    model = Gemma4TextModel(cfg).eval()  # the whole tiny model: Gemma-4 forces its last layer to full attention
    prefix = "model.language_model."
    with safe_open(str(src / "model.safetensors"), "pt") as f:
        model.load_state_dict({k[len(prefix):]: f.get_tensor(k).float() for k in f.keys() if k.startswith(prefix)},
                              strict=True)
    model = model.to(torch.bfloat16)
    counts = [0] * MOE_EXPERTS

    def hook(module, args):
        for e, r in enumerate(gptq_moe.routed_tokens(args[1], 512, MOE_EXPERTS)):
            counts[e] += r.numel()

    model.layers[0].experts.register_forward_pre_hook(hook)
    with torch.no_grad():
        for s0 in range(0, len(rows), 8):
            model(input_ids=torch.tensor(rows[s0:s0 + 8]))
    return counts


def cold_threshold(counts: list[int]) -> tuple[int, int]:
    """(threshold, number of cold experts): the widest gap among the 1..4 least-used experts, so that a few
    tokens of numerical difference between this pilot and the quantizer cannot change which experts are cold."""
    ordered = sorted(counts)
    n_cold = max(range(1, 5), key=lambda k: ordered[k] - ordered[k - 1])
    return (ordered[n_cold - 1] + ordered[n_cold]) // 2 + 1, n_cold


# ---------------------------------------------------------------------------
# Gemma-4 (Had64 + Had128, k_eq_v, dense MLP + routed experts, cold experts), shared by several tests
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def gemma(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("gemma")
    src, tensors, _ = make_gemma4_moe(tmp / "bf16")
    corpus = random_corpus(tmp / "corpus.pt")
    rows = torch.load(corpus, weights_only=True)["cal_rows"]
    counts = layer0_routed_counts(src, rows)
    threshold, n_cold = cold_threshold(counts)
    layers, res = quantize(src, tmp / "stage", corpus, "--min-expert-tokens", str(threshold))
    return {"tmp": tmp, "src": src, "tensors": tensors, "corpus": corpus, "layers": layers, "res": res,
            "threshold": threshold, "n_cold": n_cold, "counts": counts}


def test_gemma4_scoreboard_gptq_beats_rtn_on_every_domain(gemma):
    res = gemma["res"]
    assert res["meta"]["eval_domains"] == ["wt2", "code"]
    for arm in ARMS:
        for dom in ("wt2", "code"):
            assert all(math.isfinite(v) for v in res["results"][arm][dom].values())
    for dom in ("wt2", "code"):
        rtn = res["results"]["RTN_W4A16"][dom]["kl"]
        gptq = res["results"]["V2_GPTQ_W4A16"][dom]["kl"]
        assert res["results"]["BF16_reference"][dom]["kl"] == 0.0
        assert gptq < rtn, f"{dom}: V2_GPTQ KL {gptq} is not below RTN KL {rtn}"
        assert res["results"]["V2_GPTQ_W4A8"][dom]["kl"] < 1.5 * rtn
        # activation rounding makes the W4A8 arm differ from W4A16; equal values would mean the experts skipped it
        assert res["results"]["V2_GPTQ_W4A8"][dom]["kl"] != res["results"]["V2_GPTQ_W4A16"][dom]["kl"]
        # V2_GPTQ_AUTO matches live HF_INT4_G16_MODE=auto on MoE: dense W4A8 + experts W4A16
        assert "V2_GPTQ_AUTO" in res["results"]
        auto_kl = res["results"]["V2_GPTQ_AUTO"][dom]["kl"]
        assert math.isfinite(auto_kl) and auto_kl < 1.5 * rtn
        assert auto_kl != res["results"]["V2_GPTQ_W4A8"][dom]["kl"]
        assert auto_kl != res["results"]["V2_GPTQ_W4A16"][dom]["kl"]


def test_gemma4_cold_experts_are_rtn_and_the_rest_are_guarded_gptq(gemma):
    res, counts, threshold = gemma["res"], gemma["counts"], gemma["threshold"]
    layer0 = res["layer_logs"]["L000"]["experts"]["experts"]
    assert layer0["cold_experts"] == [e for e in range(MOE_EXPERTS) if counts[e] < threshold]
    assert len(layer0["cold_experts"]) == gemma["n_cold"] and layer0["min_expert_tokens"] == threshold
    # the pilot is a plain transformers forward: a few near-tie routing decisions may differ by a token or two
    assert layer0["routed_tokens_min"] == pytest.approx(min(counts), rel=0.01)
    assert layer0["routed_tokens_max"] == pytest.approx(max(counts), rel=0.01)
    modes = res["meta"]["stability_guard"]["solver_modes"]
    assert modes["rtn_cold_expert"] >= gemma["n_cold"] * len(EXPERT_PROJECTIONS)
    assert modes["gptq_default"] > 0
    assert res["meta"]["quantized_expert_matrices"] == 2 * MOE_EXPERTS * 3
    assert res["meta"]["quantized_modules_count"] == 13  # layer 0: q k v o + 3 mlp; layer 1: q k o + 3 mlp (k_eq_v)
    _, meta = layer_file_contents(gemma["layers"])
    for e in layer0["cold_experts"]:
        for proj in EXPERT_PROJECTIONS:
            assert meta[f"model.language_model.layers.0.experts.{e}.{proj}.solver_mode"] == "rtn_cold_expert"
    hot = next(e for e in range(MOE_EXPERTS) if e not in layer0["cold_experts"])
    assert meta[f"model.language_model.layers.0.experts.{hot}.gate_proj.solver_mode"] != "rtn_cold_expert"


def test_gemma4_layer_files_pin_format_blocks_and_source_digests(gemma):
    tensors, meta = layer_file_contents(gemma["layers"])
    src = gemma["tensors"]
    assert {meta[k] for k in meta if k.endswith(".had_block")} == {"64", "128"}
    assert meta["format_version"] == "hf_int4_g16/2" and meta["had_seed"] == str(HAD_SEED)
    # full-attention layer 1 has no v_proj (attention_k_eq_v); the router stays out of the quantized set
    assert not any(".layers.1.self_attn.v_proj" in k or ".router." in k for k in tensors)
    assert "model.language_model.layers.0.self_attn.v_proj.q_pack" in tensors
    prefixes = [k[: -len(".src_sha256")] for k in meta if k.endswith(".src_sha256")]
    assert len(prefixes) == 13 + 2 * MOE_EXPERTS * 3
    inter = 192
    for ns in ("model.language_model.layers.0.experts", "model.language_model.layers.1.experts"):
        fused_gu, fused_dn = src[ns + ".gate_up_proj"], src[ns + ".down_proj"]
        for e in range(MOE_EXPERTS):
            for proj, weight in (("gate_proj", fused_gu[e, :inter]), ("up_proj", fused_gu[e, inter:]),
                                 ("down_proj", fused_dn[e])):
                prefix = f"{ns}.{e}.{proj}"
                assert meta[prefix + ".src_sha256"] == tensor_manifest.tensor_sha256(weight)
                assert meta[prefix + ".had_block"] == ("64" if proj == "down_proj" else "128")
                q, u, d = (tensors[f"{prefix}.{EXPERT_TENSOR_SUFFIXES[r]}"] for r in ("q_pack", "u_pack", "d_row"))
                assert meta[prefix + ".packed_sha256"] == tensor_manifest.packed_sha256(q, u, d)


@pytest.fixture(scope="module")
def gemma_export(gemma):
    out = gemma["tmp"] / "export"
    report = convert(gemma["src"], out, device="cpu", packed_from=gemma["layers"])
    return out, report


def test_gemma4_packed_export_is_v2_with_both_blocks_and_every_tensor_equal(gemma, gemma_export):
    out, report = gemma_export
    exported = read_tensors(out)
    tensors, _ = layer_file_contents(gemma["layers"])
    for key, tensor in tensors.items():
        assert torch.equal(tensor, exported[key]), key
    qc = json.loads((out / "quantization_config.json").read_text())
    assert qc["format_version"] == "hf_int4_g16/2" and qc["quantizer"] == "full_h_uncentered_gptq_v1"
    assert qc["had_block_rule"] == "per projection: 128 if K % 128 == 0 else 64" and qc["biascorr_scope"] == "none"
    assert {m["had_block"] for m in qc["quantized_modules"].values()} == {64, 128}
    assert set(qc["moe_modules"]) == {"layers.0.experts", "layers.1.experts"}
    assert {p["had_block"] for m in qc["moe_modules"].values() for p in m["projections"].values()} == {64, 128}
    assert sorted(qc["sign_sha256_by_k"]) == ["192", "256", "512"]  # expert + dense widths, global o_proj
    # routers and every norm stay as they are in the source; no packed tensor exists for them
    assert torch.equal(exported["model.language_model.layers.0.router.proj.weight"],
                       gemma["tensors"]["model.language_model.layers.0.router.proj.weight"])
    assert not any(k.startswith("model.language_model.layers.0.router.proj.q") for k in exported)
    assert report["format_version"] == "hf_int4_g16/2"
    assert report["stats"]["quantized_expert_matrices"] == 2 * MOE_EXPERTS * 3
    assert report["packed_from"]["quantizer"] == "full_h_uncentered_gptq_v1"
    assert report["packed_from"]["solver_modes"]["rtn_cold_expert"] >= 3 * gemma["n_cold"]


def test_gemma4_cold_expert_bytes_equal_the_rtn_export(gemma, gemma_export):
    out, _ = gemma_export
    convert(gemma["src"], gemma["tmp"] / "rtn", device="cpu")
    rtn, got = read_tensors(gemma["tmp"] / "rtn"), read_tensors(out)
    assert rtn.keys() == got.keys()
    cold = gemma["res"]["layer_logs"]["L000"]["experts"]["experts"]["cold_experts"]
    ns = "model.language_model.layers.0.experts"
    for e in cold:
        for proj in EXPERT_PROJECTIONS:
            for suffix in EXPERT_TENSOR_SUFFIXES.values():
                if suffix == "bias_corr":
                    continue
                assert torch.equal(rtn[f"{ns}.{e}.{proj}.{suffix}"], got[f"{ns}.{e}.{proj}.{suffix}"])
    hot = next(e for e in range(MOE_EXPERTS) if e not in cold)
    assert not torch.equal(rtn[f"{ns}.{hot}.down_proj.qweight"], got[f"{ns}.{hot}.down_proj.qweight"])


def test_gemma4_manifest_and_public_verifier_pass(gemma, gemma_export):
    out, report = gemma_export
    manifest = tensor_manifest.verify_manifest(out, pack_unpack=True)
    assert manifest["schema"] == "hf_int4_g16_tensor_sha256/1" and manifest["format_version"] == "hf_int4_g16/2"
    pairs = report["tensor_sha256_manifest"]["verification"]["pack_unpack_pairs_checked"]
    assert pairs == 13 + 2 * MOE_EXPERTS * 3
    verifier = next((p for p in VERIFIER_CANDIDATES if p.is_file()), None)
    if verifier is None:
        pytest.skip("verify_public_hf_checkpoint.py is not on this machine")
    run = subprocess.run([sys.executable, str(verifier), "--manifest", str(out / "tensor_sha256_manifest.json"),
                          "--checkpoint-dir", str(out)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    # tampering one expert byte must fail the standalone verifier too
    bad = gemma["tmp"] / "tampered"
    shutil.copytree(out, bad)
    shard = next(bad.glob("model-*.safetensors"))
    data = bytearray(shard.read_bytes())
    data[-1] ^= 0x01
    shard.write_bytes(bytes(data))
    run = subprocess.run([sys.executable, str(verifier), "--manifest", str(bad / "tensor_sha256_manifest.json"),
                          "--checkpoint-dir", str(bad)], capture_output=True, text=True)
    assert run.returncode == 1, run.stdout + run.stderr


def test_the_w4a8_arm_runs_the_expert_path_and_experts_use_the_group_dampings(tmp_path, monkeypatch):
    """Wiring of the quantizer on a MoE model: every layer installs the live W4A8 expert forward and runs it on both
    eval domains, and each solver gets its group's damping (gate/up ``mlp_in`` 0.10, down ``mlp_down`` 0.35)."""
    installed, ran, solvers = [], [], []
    real_forward, real_solver = gptq_family.w4a8_experts_forward, gptq_family.GroupSolver

    def spy_forward(*args, **kwargs):
        installed.append(1)
        forward = real_forward(*args, **kwargs)

        def counted(*a, **k):
            ran.append(1)
            return forward(*a, **k)
        return counted

    class SpySolver(real_solver):
        def __init__(self, H_mean, damp, device, log=None):
            solvers.append((int(H_mean.shape[0]), damp))
            super().__init__(H_mean, damp, device, log)

    monkeypatch.setattr(gptq_family, "w4a8_experts_forward", spy_forward)
    monkeypatch.setattr(gptq_family, "GroupSolver", SpySolver)
    src, _, _ = make_gemma4_moe(tmp_path / "bf16")
    quantize(src, tmp_path / "stage", random_corpus(tmp_path / "corpus.pt"), "--min-expert-tokens", "1")
    assert len(installed) == 2 and len(ran) == 2 * 2  # 2 layers x (wt2, code)
    # widths: 256 = hidden (attn_in, o_proj of the sliding layer, gate/up), 512 = global o_proj, 192 = down_proj
    assert set(solvers) == {(256, 0.05), (512, 0.05), (256, 0.10), (192, 0.35)}


def test_the_coverage_check_names_what_is_missing_or_unexpected(gemma, tmp_path):
    from hf_int4_g16_xpu.converter import dry_run_layer_mapping

    plan = dry_run_layer_mapping(gemma["src"])
    banks = [type("Bank", (), {"namespace": f"model.language_model.layers.{i}.experts", "num_experts": MOE_EXPERTS})()
             for i in range(2)]
    assert gptq_family.check_packed_coverage(gemma["layers"], plan, banks) == 13 + 2 * MOE_EXPERTS * 3
    short = tmp_path / "short"
    shutil.copytree(gemma["layers"], short)
    _edit_layer(short / "layer_001.safetensors",
                meta_edit=lambda m: m.pop("model.language_model.layers.1.experts.5.up_proj.src_sha256"))
    with pytest.raises(ValueError, match=r"missing \['model.language_model.layers.1.experts.5.up_proj'\]"):
        gptq_family.check_packed_coverage(short, plan, banks)
    with pytest.raises(ValueError, match="unexpected"):
        gptq_family.check_packed_coverage(gemma["layers"], plan, banks[:1])


# ---------------------------------------------------------------------------
# Independent oracle: the quantizer's BF16 reference stream is a plain full-model transformers forward
# ---------------------------------------------------------------------------
def _nll(logits: torch.Tensor, rows) -> float:
    ids = torch.tensor(rows)
    logp = F.log_softmax(logits[:, :-1].float(), dim=-1)
    return float(-logp.gather(-1, ids[:, 1:, None]).mean())


def _gemma_full_model_logits(src: Path, tensors: dict, rows, softcap: bool = True) -> torch.Tensor:
    """Logits of the whole Gemma-4 text model run by transformers itself (its own embedding scale, masks, per-type
    RoPE, k_eq_v), tied head and final-logit softcap."""
    from transformers import Gemma4TextConfig, Gemma4TextModel

    raw = json.loads((src / "config.json").read_text())["text_config"]
    cfg = Gemma4TextConfig(**raw)
    cfg._attn_implementation = "sdpa"
    model = Gemma4TextModel(cfg).eval()
    prefix = "model.language_model."
    model.load_state_dict({k[len(prefix):]: v.float() for k, v in tensors.items() if k.startswith(prefix)}, strict=True)
    model = model.to(torch.bfloat16)
    with torch.no_grad():
        hidden = model(input_ids=torch.tensor(rows)).last_hidden_state
        logits = F.linear(hidden, tensors[prefix + "embed_tokens.weight"]).float()
    cap = raw["final_logit_softcapping"]
    return torch.tanh(logits / cap) * cap if softcap else logits


def test_gemma4_bf16_reference_equals_a_plain_transformers_forward(gemma):
    """Checks embedding scale, sliding and full masks, per-layer-type RoPE, k_eq_v, the router, dense MLP + experts,
    the tied head and the logit softcap together.  Oracle sensitivity: the same forward without the softcap, and the
    quantized arms, are far outside the tolerance."""
    corpus = torch.load(gemma["corpus"], weights_only=True)
    for dom, key in (("wt2", "wt_eval_rows"), ("code", "code_eval_rows")):
        rows = corpus[key]
        want = _nll(_gemma_full_model_logits(gemma["src"], gemma["tensors"], rows), rows)
        got = gemma["res"]["results"]["BF16_reference"][dom]["nll"]
        assert got == pytest.approx(want, rel=2e-3), (dom, got, want)
        no_cap = _nll(_gemma_full_model_logits(gemma["src"], gemma["tensors"], rows, softcap=False), rows)
        assert abs(no_cap - want) / want > 10 * 2e-3, "the oracle would not notice a missing softcap"
        assert abs(gemma["res"]["results"]["RTN_W4A16"][dom]["nll"] - got) / got > 0 and math.isfinite(want)


def test_olmoe_bf16_reference_equals_a_plain_transformers_forward(tmp_path):
    from transformers import OlmoeForCausalLM

    src, _ = make_olmoe(tmp_path / "bf16")
    corpus = random_corpus(tmp_path / "corpus.pt")
    _, res = quantize(src, tmp_path / "stage", corpus, "--min-expert-tokens", "1")
    model = OlmoeForCausalLM.from_pretrained(src, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    payload = torch.load(corpus, weights_only=True)
    for dom, key in (("wt2", "wt_eval_rows"), ("code", "code_eval_rows")):
        with torch.no_grad():
            logits = model(input_ids=torch.tensor(payload[key])).logits
        assert res["results"]["BF16_reference"][dom]["nll"] == pytest.approx(_nll(logits, payload[key]), rel=2e-3)


# ---------------------------------------------------------------------------
# --packed-from refusals on a MoE source
# ---------------------------------------------------------------------------
def _edit_layer(path: Path, tensors=None, meta_edit=None):
    data = load_file(str(path))
    with safe_open(str(path), "pt") as f:
        meta = dict(f.metadata())
    data.update(tensors or {})
    if meta_edit:
        meta_edit(meta)
    save_file(data, str(path), metadata=meta)


@pytest.fixture
def packed_copy(gemma):
    dst = gemma["tmp"] / "packed-copy"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(gemma["layers"], dst)
    return dst


NS0 = "model.language_model.layers.0.experts"


def test_edited_expert_bytes_with_untouched_metadata_are_refused(gemma, packed_copy):
    path = packed_copy / "layer_000.safetensors"
    q = load_file(str(path))[f"{NS0}.2.down_proj.qweight"].clone()
    q[0, 0] ^= 1
    _edit_layer(path, {f"{NS0}.2.down_proj.qweight": q})
    with pytest.raises(ValueError, match=r"layers\.0\.experts\.2\.down_proj: packed tensors sha256"):
        convert(gemma["src"], gemma["tmp"] / "bad1", device="cpu", packed_from=packed_copy)
    assert not (gemma["tmp"] / "bad1").exists()


def test_a_changed_expert_source_weight_is_refused(gemma, packed_copy):
    src = gemma["tmp"] / "src-changed"
    if src.exists():
        shutil.rmtree(src)
    tensors = dict(gemma["tensors"])
    key = f"{NS0}.down_proj"
    changed = tensors[key].clone()
    changed[4, 0, 0] += 0.5
    tensors[key] = changed
    src.mkdir()
    save_file(tensors, str(src / "model.safetensors"))
    for name in ("config.json", "model.safetensors.index.json"):
        shutil.copy(gemma["src"] / name, src / name)
    with pytest.raises(ValueError, match=r"layers\.0\.experts\.4\.down_proj: source weight sha256"):
        convert(src, gemma["tmp"] / "bad2", device="cpu", packed_from=packed_copy)


def test_an_expert_had_block_that_differs_from_the_weights_is_refused(gemma, packed_copy):
    _edit_layer(packed_copy / "layer_000.safetensors",
                meta_edit=lambda m: m.update({f"{NS0}.1.down_proj.had_block": "128"}))
    with pytest.raises(ValueError, match=r"experts\.1\.down_proj: packed had_block '128' != the weight's Had64"):
        convert(gemma["src"], gemma["tmp"] / "bad3", device="cpu", packed_from=packed_copy)


@pytest.mark.parametrize("version", ["hf_int4_g16/1", "hf_int4_g16/0"])
def test_a_moe_export_needs_format_2_layer_files(gemma, packed_copy, version):
    for path in packed_copy.glob("*.safetensors"):
        _edit_layer(path, meta_edit=lambda m: m.update({"format_version": version}))
    with pytest.raises(ValueError, match="format_version"):
        convert(gemma["src"], gemma["tmp"] / "bad4", device="cpu", packed_from=packed_copy)


def test_layer_files_that_disagree_on_format_version_are_refused(gemma, packed_copy):
    _edit_layer(packed_copy / "layer_001.safetensors", meta_edit=lambda m: m.update({"format_version": "hf_int4_g16/1"}))
    with pytest.raises(ValueError, match="disagree on format_version"):
        convert(gemma["src"], gemma["tmp"] / "bad5", device="cpu", packed_from=packed_copy)


def test_a_missing_or_foreign_expert_matrix_is_refused(gemma, packed_copy):
    path = packed_copy / "layer_001.safetensors"
    data = load_file(str(path))
    with safe_open(str(path), "pt") as f:
        meta = dict(f.metadata())
    prefix = "model.language_model.layers.1.experts.6.up_proj"
    for suffix in ("qweight", "scales", "scale_super"):
        del data[f"{prefix}.{suffix}"]
    for field in ("src_sha256", "packed_sha256", "had_block", "solver_mode", "routed_tokens"):
        meta.pop(f"{prefix}.{field}")
    save_file(data, str(path), metadata=meta)
    with pytest.raises(ValueError, match=r"no precomputed packed tensors for .*experts\.6\.up_proj"):
        convert(gemma["src"], gemma["tmp"] / "bad6", device="cpu", packed_from=packed_copy)


def test_an_expert_layer_file_missing_its_scale_tensor_is_refused(gemma, packed_copy):
    path = packed_copy / "layer_000.safetensors"
    data = load_file(str(path))
    with safe_open(str(path), "pt") as f:
        meta = dict(f.metadata())
    del data[f"{NS0}.3.gate_proj.scale_super"]
    save_file(data, str(path), metadata=meta)
    with pytest.raises(ValueError, match=r"experts\.3\.gate_proj has qweight but no \['d_row'\]"):
        convert(gemma["src"], gemma["tmp"] / "bad7", device="cpu", packed_from=packed_copy)


# ---------------------------------------------------------------------------
# Resume: guard and run settings are pinned
# ---------------------------------------------------------------------------
def test_resume_file_pins_guard_and_moe_run_settings(gemma):
    ck = torch.load(gemma["tmp"] / "stage" / "v2_gptq_resume.pt", map_location="cpu", weights_only=True)
    assert ck["guard"] == gptq_family.guard_config()
    assert ck["run"] == {"min_expert_tokens": gemma["threshold"]}
    assert ck["quantized_expert_count"] == 2 * MOE_EXPERTS * 3


def test_resume_refuses_a_different_min_expert_tokens(gemma):
    stage = gemma["tmp"] / "stage-copy"
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(gemma["tmp"] / "stage", stage)
    with pytest.raises(ValueError, match="run settings .*min_expert_tokens"):
        quantize(gemma["src"], stage, gemma["corpus"], "--min-expert-tokens", str(gemma["threshold"] + 1))
    layers, again = quantize(gemma["src"], stage, gemma["corpus"], "--min-expert-tokens", str(gemma["threshold"]))
    assert again["results"] == gemma["res"]["results"]  # same settings: the finished resume file is accepted


def test_resume_refuses_a_changed_guard_on_a_moe_run(gemma, monkeypatch):
    stage = gemma["tmp"] / "stage-guard"
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(gemma["tmp"] / "stage", stage)
    monkeypatch.setattr(gptq_family, "GUARD_SQNR_MARGIN_DB", 3.0)
    with pytest.raises(ValueError, match="guard settings"):
        quantize(gemma["src"], stage, gemma["corpus"], "--min-expert-tokens", str(gemma["threshold"]))


# ---------------------------------------------------------------------------
# Chat-templated OOD domain
# ---------------------------------------------------------------------------
def test_chat_eval_adds_the_ood_chat_domain_with_its_own_row_count(tmp_path):
    src, _ = make_olmoe(tmp_path / "bf16")
    corpus = random_corpus(tmp_path / "corpus.pt")
    chat = random_chat_eval(tmp_path / "chat.pt", n_rows=8)  # 8 rows, the wt2 and code sets have 4
    _, res = quantize(src, tmp_path / "stage", corpus, "--chat-eval", str(chat))
    assert res["meta"]["eval_domains"] == ["wt2", "code", "ood_chat"]
    assert res["meta"]["chat_eval"]["n_rows"] == 8 and res["meta"]["chat_eval"]["file"] == "chat.pt"
    for arm in ARMS:
        assert set(res["results"][arm]) == {"wt2", "code", "ood_chat"}
        assert all(math.isfinite(v) for v in res["results"][arm]["ood_chat"].values())
    assert res["results"]["BF16_reference"]["ood_chat"]["kl"] == 0.0
    assert res["results"]["V2_GPTQ_W4A16"]["ood_chat"]["kl"] < res["results"]["RTN_W4A16"]["ood_chat"]["kl"]
    assert set(res["paired_blk32_bootstrap_95ci"]["V2_GPTQ_W4A16_minus_RTN_W4A16"]) == {"wt2", "code", "ood_chat"}
    per_token = np.load(tmp_path / "stage" / "v2_gptq_kl_pertoken.npz")
    assert len(per_token["ood_chat__V2_GPTQ_W4A16"]) == 8 * 511 and len(per_token["wt2__V2_GPTQ_W4A16"]) == 4 * 511
    ck = torch.load(tmp_path / "stage" / "v2_gptq_resume.pt", map_location="cpu", weights_only=True)
    assert ck["run"]["eval_domains"] == ["wt2", "code", "ood_chat"]
    assert ck["run"]["chat_eval_sha256"] == res["meta"]["chat_eval"]["ood_chat_eval_sha256"]
    with pytest.raises(ValueError, match="run settings"):  # resuming without the chat domain is refused
        quantize(src, tmp_path / "stage", corpus)


def test_chat_eval_file_is_checked_for_digest_shape_and_calibration_overlap(tmp_path):
    src, _ = make_olmoe(tmp_path / "bf16")
    corpus = random_corpus(tmp_path / "corpus.pt")
    cal = torch.load(corpus, weights_only=True)["cal_rows"]
    good = np.random.default_rng(1).integers(0, VOCAB, (4, 512)).tolist()

    def refused(name, pattern, rows=None, payload=None):
        path = tmp_path / f"{name}.pt"
        if payload is not None:
            torch.save(payload, path)
        else:
            random_chat_eval(path, rows=rows)
        with pytest.raises(ValueError, match=pattern):
            quantize(src, tmp_path / f"stage-{name}", corpus, "--chat-eval", str(path))

    refused("nokeys", "need ood_chat_eval_rows", payload={"rows": good})
    tampered = [list(r) for r in good]
    tampered[0][5] = (tampered[0][5] + 1) % VOCAB
    refused("sha", "ood_chat_eval_sha256", payload={"ood_chat_eval_rows": tampered, "meta": {"ood_chat_eval_sha256": sha_ids(good)}})
    leaky = [list(r) for r in good]
    leaky[2][100:110] = cal[7][50:60]  # ten calibration tokens copied into a chat row: shared 6-grams
    refused("overlap", "share .* 6-grams with the calibration rows", rows=leaky)
    refused("short", "rows of 512 tokens", rows=[r[:500] for r in good])


class FakeChatTokenizer:
    chat_template = "{fake}"
    bos_token_id = 1  # the template starts every conversation with BOS

    def apply_chat_template(self, messages, tokenize=False):
        assert tokenize is False
        return "<bos>" + "".join(f"<{m['role']}>{m['content']}" for m in messages)

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [1] + [2 + (ord(c) % 90) for c in text[len("<bos>"):]]  # 1 stands for the template's start token


def test_chat_rows_start_at_a_conversation_boundary_and_have_exact_length(tmp_path):
    lines = [json.dumps({"prompt": "q" * 150, "response": "a" * 250}) for _ in range(5)]
    lines.append(json.dumps({"messages": [{"role": "user", "content": "hello"}]}))
    path = tmp_path / "chat.jsonl"
    path.write_text("\n".join(lines))
    conversations = gptq_corpus.read_chat_prompts(str(path))
    rows = gptq_corpus.build_chat_eval_rows(FakeChatTokenizer(), conversations * 2, 4)
    assert len(rows) == 4 and all(len(r) == 512 and r[0] == 1 for r in rows)
    with pytest.raises(ValueError, match="need 4"):
        gptq_corpus.build_chat_eval_rows(FakeChatTokenizer(), conversations[:3], 4)
    no_template = FakeChatTokenizer()
    no_template.chat_template = None
    with pytest.raises(ValueError, match="no chat_template"):
        gptq_corpus.build_chat_eval_rows(no_template, conversations, 4)
    (tmp_path / "bad.jsonl").write_text(json.dumps({"text": "no prompt here"}))
    with pytest.raises(ValueError, match="'messages' list or a 'prompt' string"):
        gptq_corpus.read_chat_prompts(str(tmp_path / "bad.jsonl"))


def test_the_chat_eval_builder_writes_a_file_the_quantizer_accepts_and_refuses_overlap(tmp_path, monkeypatch):
    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", staticmethod(lambda d: FakeChatTokenizer()))
    corpus = random_corpus(tmp_path / "corpus.pt")
    prompts = tmp_path / "chat.jsonl"
    prompts.write_text("\n".join(json.dumps({"prompt": f"question {i} " + "x" * 120, "response": f"answer {i} " + "y" * 240})
                                  for i in range(12)))
    out = tmp_path / "chat_eval.pt"
    gptq_corpus.main([str(tmp_path), str(out), "--corpus", str(corpus), "--chat-prompts", str(prompts), "--chat-rows", "4"])
    payload = torch.load(out, weights_only=True)
    assert len(payload["ood_chat_eval_rows"]) == 4 and payload["meta"]["n_rows"] == 4
    assert payload["meta"]["cal_sha256"] == torch.load(corpus, weights_only=True)["meta"]["cal_sha256"]
    rows, info = gptq_family.read_eval_rows(torch.load(corpus, weights_only=True), torch.load(corpus, weights_only=True)["meta"], str(out))
    assert list(rows) == ["wt2", "code", "ood_chat"] and info["n_rows"] == 4
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        gptq_corpus.main([str(tmp_path), str(out), "--corpus", str(corpus), "--chat-prompts", str(prompts)])
    # a calibration row that repeats a chat-row 6-gram makes the build fail closed
    leaky = torch.load(corpus, weights_only=True)
    leaky["cal_rows"][3][10:30] = payload["ood_chat_eval_rows"][1][100:120]
    leaky["meta"]["cal_sha256"] = sha_ids(leaky["cal_rows"])
    torch.save(leaky, tmp_path / "leaky.pt")
    with pytest.raises(ValueError, match="share .* 6-grams with the calibration rows"):
        gptq_corpus.main([str(tmp_path), str(tmp_path / "chat2.pt"), "--corpus", str(tmp_path / "leaky.pt"),
                          "--chat-prompts", str(prompts), "--chat-rows", "4"])


def test_the_block_bootstrap_takes_any_whole_number_of_windows():
    rng = np.random.default_rng(0)
    for windows in (4, 8):
        a = rng.random(windows * 511)
        ci = gptq_family.blk32_paired_ci_windowed(a, a - 0.05, n_boot=200)
        assert ci["delta_a_minus_b"] == pytest.approx(0.05) and ci["significant"]
    with pytest.raises(ValueError, match="whole windows"):
        gptq_family.blk32_paired_ci_windowed(np.zeros(1000), np.zeros(1000))


# ---------------------------------------------------------------------------
# OLMoE (fused experts) and Qwen3-MoE (per-expert tensors on disk): Had128 everywhere
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("maker,name", [(make_olmoe, "olmoe"), (make_qwen3_moe, "qwen3_moe")])
def test_had128_moe_end_to_end(tmp_path, maker, name):
    src, tensors = maker(tmp_path / "bf16")
    corpus = random_corpus(tmp_path / "corpus.pt")
    layers, res = quantize(src, tmp_path / "stage", corpus, "--min-expert-tokens", "1")
    for dom in ("wt2", "code"):
        assert res["results"]["V2_GPTQ_W4A16"][dom]["kl"] < res["results"]["RTN_W4A16"][dom]["kl"], (name, dom)
    assert res["meta"]["quantized_expert_matrices"] == 2 * MOE_EXPERTS * 3
    assert res["meta"]["quantized_modules_count"] == 8  # q k v o per layer; the router is not quantized
    _, meta = layer_file_contents(layers)
    assert meta["format_version"] == "hf_int4_g16/2"  # experts alone make it /2
    assert {meta[k] for k in meta if k.endswith(".had_block")} == {"128"}
    out = tmp_path / "export"
    report = convert(src, out, device="cpu", packed_from=layers)
    qc = json.loads((out / "quantization_config.json").read_text())
    assert qc["format_version"] == "hf_int4_g16/2" and len(qc["moe_modules"]) == 2
    assert {p["had_block"] for m in qc["moe_modules"].values() for p in m["projections"].values()} == {128}
    assert report["stats"]["quantized_expert_matrices"] == 2 * MOE_EXPERTS * 3
    packed, exported = layer_file_contents(layers)[0], read_tensors(out)
    assert all(torch.equal(t, exported[k]) for k, t in packed.items())
    assert tensor_manifest.verify_manifest(out, pack_unpack=True)["tensor_count"] == len(exported)
    router = "model.layers.0.mlp.gate.weight"
    assert torch.equal(exported[router], tensors[router]) and router[:-len(".weight")] + ".q_pack" not in exported


def test_qwen35_moe_end_to_end_with_a_shared_expert_and_gdn_layers(tmp_path):
    """Hybrid GDN + routed experts + a shared expert that reads flattened 2D input; Had64 expert ``down_proj``."""
    src, tensors, _ = make_qwen35_moe(tmp_path / "bf16")
    layers, res = quantize(src, tmp_path / "stage", random_corpus(tmp_path / "corpus.pt"), "--min-expert-tokens", "1")
    for dom in ("wt2", "code"):
        assert res["results"]["V2_GPTQ_W4A16"][dom]["kl"] < res["results"]["RTN_W4A16"][dom]["kl"], dom
    assert res["meta"]["quantized_expert_matrices"] == 4 * MOE_EXPERTS * 3
    packed, meta = layer_file_contents(layers)
    assert meta["format_version"] == "hf_int4_g16/2"
    assert {meta[k] for k in meta if k.endswith(".had_block")} == {"64", "128"}
    ns = "model.language_model.layers.0"
    for name in ("shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert.down_proj"):
        assert f"{ns}.mlp.{name}.q_pack" in packed  # dense linears of the MoE block are quantized
    assert not any(k.startswith(f"{ns}.mlp.gate.") or "shared_expert_gate" in k for k in packed)
    out = tmp_path / "export"
    convert(src, out, device="cpu", packed_from=layers)
    exported = read_tensors(out)
    assert all(torch.equal(t, exported[k]) for k, t in packed.items())
    assert torch.equal(exported[f"{ns}.mlp.shared_expert_gate.weight"], tensors[f"{ns}.mlp.shared_expert_gate.weight"])
    assert tensor_manifest.verify_manifest(out, pack_unpack=True)["format_version"] == "hf_int4_g16/2"


def test_an_opted_out_expert_bank_stays_bf16_and_matches_the_converter(tmp_path):
    src, tensors = make_olmoe(tmp_path / "bf16")
    skip = DEFAULT_SKIP + ",experts"
    layers, res = quantize(src, tmp_path / "stage", random_corpus(tmp_path / "corpus.pt"), "--skip-patterns", skip)
    assert "quantized_expert_matrices" not in res["meta"]
    packed, meta = layer_file_contents(layers)
    assert meta["format_version"] == "hf_int4_g16/1"  # dense Had128 only
    assert not any(".experts." in k for k in packed)
    out = tmp_path / "export"
    convert(src, out, device="cpu", skip_patterns=skip, packed_from=layers)
    exported = read_tensors(out)
    assert torch.equal(exported["model.layers.1.mlp.experts.gate_up_proj"], tensors["model.layers.1.mlp.experts.gate_up_proj"])
    with pytest.raises(ValueError, match="format_version"):  # default patterns also pack the experts: /2, not /1
        convert(src, tmp_path / "bad", device="cpu", packed_from=layers)
    ck = torch.load(tmp_path / "stage" / "v2_gptq_resume.pt", map_location="cpu", weights_only=True)
    assert ck["run"] == {"skip_patterns": skip}


# ---------------------------------------------------------------------------
# Unit rules
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k,block", [(2816, 128), (704, 64), (2112, 64), (256, 128), (192, 64)])
def test_rotation_round_trip_uses_the_format_block(k, block):
    from hf_int4_g16_xpu.format import had_block_for_k
    assert had_block_for_k(k) == block
    x = torch.randn(5, k)
    signs = signs_for_k(k, HAD_SEED)
    xr = rotate_had_noperm(x, signs)
    assert torch.allclose(gptq_family.unrot_noperm_f32(xr, signs), x, atol=2e-5)
    assert not torch.allclose(xr, x)


def test_a_width_off_the_hadamard_grid_is_refused_by_the_format_helpers():
    with pytest.raises(ValueError, match="multiple of 128"):
        gptq_family.unrot_noperm_f32(torch.zeros(2, 96), torch.ones(96))


def test_routed_tokens_exclude_position_zero_and_count_every_slot():
    seq = 4
    ids = torch.tensor([[0, 1], [2, 3], [0, 2], [1, 3],      # sequence 0, token 0 is its position 0
                        [3, 1], [0, 1], [2, 3], [0, 3]])     # sequence 1, token 4 is its position 0
    rows = gptq_moe.routed_tokens(ids, seq, 4)
    assert [r.tolist() for r in rows] == [[2, 5, 7], [3, 5], [1, 2, 6], [1, 3, 6, 7]]
    with pytest.raises(RuntimeError, match="multiple of the sequence length"):
        gptq_moe.routed_tokens(ids[:7], seq, 4)


class _Experts(nn.Module):
    """The transformers fused-experts contract, small enough for exact checks."""

    def __init__(self, e=6, hidden=128, inter=64, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.num_experts = e
        self.gate_up_proj = nn.Parameter((torch.randn(e, 2 * inter, hidden, generator=g) / hidden ** 0.5).bfloat16(),
                                         requires_grad=False)
        self.down_proj = nn.Parameter((torch.randn(e, hidden, inter, generator=g) / inter ** 0.5).bfloat16(),
                                      requires_grad=False)
        self.act_fn = nn.SiLU()

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        for e in range(self.num_experts):
            tok, pos = torch.where(top_k_index == e)
            if tok.numel() == 0:
                continue
            gate, up = F.linear(hidden_states[tok], self.gate_up_proj[e]).chunk(2, dim=-1)
            y = F.linear(self.act_fn(gate) * up, self.down_proj[e]) * top_k_weights[tok, pos, None]
            out.index_add_(0, tok, y.to(out.dtype))
        return out


def _crafted_routing(tokens_per_expert, seq=64, e=6, hidden=128):
    """Top-1 routing where expert ``i`` gets about ``tokens_per_expert[i]`` tokens (position 0 of every sequence is
    forced to expert 0, and is not counted)."""
    ids = []
    for i, n in enumerate(tokens_per_expert):
        ids += [i] * n
    t = ((len(ids) + seq - 1) // seq) * seq
    ids += [0] * (t - len(ids))
    index = torch.tensor(ids).reshape(-1, 1)
    index[::seq] = 0  # position 0 of every sequence goes to expert 0 and must not be counted
    return torch.randn(t, hidden).bfloat16(), index, torch.ones(t, 1)


def test_expert_hessians_equal_a_brute_force_sum_over_routed_tokens():
    module = _Experts()
    counts = [90, 40, 0, 70, 3, 55]
    x, index, weights = _crafted_routing(counts)
    cap = gptq_moe.ExpertHessians(module, 64, signs_for_k(128, HAD_SEED), signs_for_k(64, HAD_SEED), "cpu")
    handle = module.register_forward_pre_hook(cap, with_kwargs=True)
    module(x, index, weights)
    handle.remove()
    cap.flush()
    keep = torch.arange(x.shape[0]) % 64 != 0
    for e in range(6):
        rows = torch.nonzero((index[:, 0] == e) & keep)[:, 0]
        assert cap.counts[e] == rows.numel()
        if rows.numel() == 0:
            with pytest.raises(ValueError, match="no routed tokens"):
                cap.take(e)
            continue
        xe = x[rows]
        gate, up = F.linear(xe, module.gate_up_proj[e]).chunk(2, dim=-1)
        h = module.act_fn(gate) * up
        xr = rotate_had_noperm(xe.float(), signs_for_k(128, HAD_SEED)).double()
        hr = rotate_had_noperm(h.float(), signs_for_k(64, HAD_SEED)).double()
        h_in, h_dn = cap.take(e)
        assert torch.allclose(h_in, xr.T @ xr / rows.numel(), rtol=1e-4, atol=1e-6)
        assert torch.allclose(h_dn, hr.T @ hr / rows.numel(), rtol=1e-4, atol=1e-6)
        assert cap._cpu["in"][e] is None  # taken Hessians leave the host
    assert gptq_moe.expert_hessian_gib(128, 2816, 704) == pytest.approx(8.0352, abs=1e-3)


def _bank_inputs(nominal, seed=0):
    module = _Experts(seed=seed)
    x, index, weights = _crafted_routing(nominal)
    cap = gptq_moe.ExpertHessians(module, 64, signs_for_k(128, HAD_SEED), signs_for_k(64, HAD_SEED), "cpu")
    handle = module.register_forward_pre_hook(cap, with_kwargs=True)
    module(x, index, weights)
    handle.remove()
    cap.flush()
    keep = torch.arange(x.shape[0]) % 64 != 0
    actual = [int(((index[:, 0] == e) & keep).sum()) for e in range(6)]
    source = type("S", (), {"num_experts": 6, "intermediate_size": 64, "hidden_size": 128,
                            "namespace": "m.layers.0.experts"})()
    fused = {"gate_up_proj": module.gate_up_proj.data.clone(), "down_proj": module.down_proj.data.clone()}
    return module, cap, source, fused, (x, index, weights), actual


def test_solve_expert_bank_applies_the_cold_rule_and_labels_it():
    module, cap, source, fused, _, actual = _bank_inputs([90, 40, 0, 70, 3, 55])
    assert cap.counts == actual and actual[2] == 0 and actual[4] == 3
    save, meta = {}, {}
    summary, arms = gptq_family.solve_expert_bank(
        module, source, cap, fused, 20, signs_for_k(128, HAD_SEED), signs_for_k(64, HAD_SEED), torch.device("cpu"),
        "t", save, meta)
    assert summary["cold_experts"] == [2, 4] and summary["experts_without_tokens"] == 1
    assert summary["solver_modes"]["rtn_cold_expert"] == 6 and summary["min_expert_tokens"] == 20
    assert summary["routed_tokens_min"] == 0 and summary["routed_tokens_max"] == max(actual)
    for e in range(6):
        for proj in EXPERT_PROJECTIONS:
            prefix = f"m.layers.0.experts.{e}.{proj}"
            assert (meta[prefix + ".solver_mode"] == "rtn_cold_expert") == (e in (2, 4))
            assert meta[prefix + ".routed_tokens"] == str(actual[e])
            if e in (2, 4):
                gate_up = fused["gate_up_proj"][e]
                w = {"gate_proj": gate_up[:64], "up_proj": gate_up[64:], "down_proj": fused["down_proj"][e]}[proj]
                rtn = quantize_pack_hf_int4(w.contiguous(), seed=HAD_SEED, device="cpu")
                for role in ("q_pack", "u_pack", "d_row"):
                    assert torch.equal(save[f"{prefix}.{EXPERT_TENSOR_SUFFIXES[role]}"], rtn[role])
    # a cold expert decodes to the same weights in the GPTQ and RTN arms; a hot expert does not
    assert torch.equal(arms["gptq_dn"][2], arms["rtn_dn"][2]) and not torch.equal(arms["gptq_dn"][0], arms["rtn_dn"][0])
    assert len(arms["tables"]) == 6 and set(arms["tables"][0]) == {"gate", "up", "down"}
    assert all(h is None for which in cap._cpu.values() for h in which)  # every Hessian left the host


def test_the_w4a8_expert_forward_matches_the_module_with_the_same_dequantized_weights():
    module, cap, source, fused, (x, index, _), _ = _bank_inputs([90, 40, 70, 70, 30, 55])
    weights = torch.full((x.shape[0], 1), 0.7)
    _, arms = gptq_family.solve_expert_bank(
        module, source, cap, fused, 1, signs_for_k(128, HAD_SEED), signs_for_k(64, HAD_SEED), torch.device("cpu"),
        "t", {}, {})

    def exact_gemm(xr, wi8_t, d_row):  # the live int8 matmul without the activation rounding
        return (xr @ wi8_t.float()) * d_row[None, :]

    run = gptq_moe.w4a8_experts_forward(module, arms["tables"], signs_for_k(128, HAD_SEED), signs_for_k(64, HAD_SEED),
                                        exact_gemm)
    got = run(x, index, weights)
    module.gate_up_proj.data, module.down_proj.data = arms["gptq_gu"], arms["gptq_dn"]
    want = module(x, index, weights)
    assert got.dtype == want.dtype == torch.bfloat16 and want.float().norm() > 1.0
    assert (got.float() - want.float()).norm() / want.float().norm() < 2e-2


def test_every_supported_family_has_the_same_experts_contract():
    from transformers import Gemma4TextConfig, Gemma4TextModel
    cfg = Gemma4TextConfig(vocab_size=32, hidden_size=128, intermediate_size=64, num_hidden_layers=1,
                           num_attention_heads=2, num_key_value_heads=2, head_dim=64, global_head_dim=64,
                           enable_moe_block=True, num_experts=4, top_k_experts=2, moe_intermediate_size=64,
                           hidden_size_per_layer_input=0, layer_types=["full_attention"], attention_k_eq_v=True)
    with torch.device("meta"):
        experts = Gemma4TextModel(cfg).layers[0].experts
    assert gptq_moe.is_experts_module(experts) and tuple(experts.gate_up_proj.shape) == (4, 128, 128)
    assert not gptq_moe.is_experts_module(nn.Linear(2, 2))


# ---------------------------------------------------------------------------
# v0.4.0: --min-expert-tokens auto (audit finding 1)
# ---------------------------------------------------------------------------
def test_min_expert_tokens_auto_is_the_default_and_resolves_to_the_expert_hidden_size():
    assert gptq_family.parse_args(["--bf16-dir", "a", "--stage-dir", "b", "--corpus", "c"]).min_expert_tokens == "auto"
    assert gptq_moe.resolve_min_expert_tokens("auto", 2816) == 2816  # Gemma-4-26B-A4B
    assert gptq_moe.resolve_min_expert_tokens("auto", 32) == 64  # never below the floor
    assert gptq_moe.resolve_min_expert_tokens(100, 2816) == 100  # an explicit integer wins
    assert gptq_moe.resolve_min_expert_tokens(1, 2816) == 1


@pytest.mark.parametrize("bad", ["0", "-5", "many", "", "2.5"])
def test_min_expert_tokens_refuses_anything_but_auto_or_a_positive_integer(bad, capsys):
    with pytest.raises(SystemExit):
        gptq_family.parse_args(["--bf16-dir", "a", "--stage-dir", "b", "--corpus", "c", "--min-expert-tokens", bad])
    assert "--min-expert-tokens" in capsys.readouterr().err
    for setting in (0, -1, True, 2.5, "many"):
        with pytest.raises(ValueError, match="min expert tokens"):
            gptq_moe.resolve_min_expert_tokens(setting, 128)


def test_auto_marks_an_under_determined_expert_cold_where_64_would_not():
    # hidden size 128: an expert with 64 to 127 tokens has a rank-deficient H_in; 64 keeps it, auto does not
    cold_sets = {}
    for setting in ("auto", 64):
        module, cap, source, fused, _, actual = _bank_inputs([90, 40, 0, 70, 3, 55])
        threshold = gptq_moe.resolve_min_expert_tokens(setting, source.hidden_size)
        summary, _ = gptq_family.solve_expert_bank(
            module, source, cap, fused, threshold, signs_for_k(128, HAD_SEED), signs_for_k(64, HAD_SEED),
            torch.device("cpu"), "t", {}, {})
        assert threshold == {"auto": 128, 64: 64}[setting]
        assert summary["cold_experts"] == [e for e, n in enumerate(actual) if n < threshold]
        cold_sets[setting] = set(summary["cold_experts"])
    in_between = [e for e, n in enumerate(actual) if 64 <= n < 128]
    assert in_between and set(in_between) == cold_sets["auto"] - cold_sets[64]


def test_a_default_run_resolves_auto_pins_the_number_and_accepts_the_same_number_on_resume(gemma, tmp_path):
    stage = tmp_path / "stage-auto"
    _, res = quantize(gemma["src"], stage, gemma["corpus"])  # no --min-expert-tokens
    hidden = 256  # tiny Gemma-4: max(64, 256)
    moe = res["meta"]
    assert moe["min_expert_tokens"] == hidden and moe["min_expert_tokens_setting"] == "auto"
    assert res["layer_logs"]["L000"]["experts"]["experts"]["min_expert_tokens"] == hidden
    ck = torch.load(stage / "v2_gptq_resume.pt", map_location="cpu", weights_only=True)
    assert ck["run"] == {"min_expert_tokens": hidden}  # the resolved number, not the word
    quantize(gemma["src"], stage, gemma["corpus"], "--min-expert-tokens", str(hidden))  # same number: accepted
    with pytest.raises(ValueError, match="run settings .*min_expert_tokens"):
        quantize(gemma["src"], stage, gemma["corpus"], "--min-expert-tokens", "64")


# ---------------------------------------------------------------------------
# v0.4.0: the resume file pins everything that decides a layer's bytes (audit finding 3)
# ---------------------------------------------------------------------------
@pytest.fixture
def finished_stage(gemma, tmp_path):
    stage = tmp_path / "stage"
    shutil.copytree(gemma["tmp"] / "stage", stage)
    return stage


def _resume(gemma, stage, corpus=None):
    return quantize(gemma["src"], stage, corpus or gemma["corpus"], "--min-expert-tokens", str(gemma["threshold"]))


def _edit_resume(stage, edit):
    path = stage / "v2_gptq_resume.pt"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    edit(ck)
    torch.save(ck, path)


def test_the_resume_file_pins_the_model_device_and_eval_digests(gemma):
    ck = torch.load(gemma["tmp"] / "stage" / "v2_gptq_resume.pt", map_location="cpu", weights_only=True)
    corpus_meta = torch.load(gemma["corpus"], weights_only=True)["meta"]
    config_sha = hashlib.sha256((gemma["src"] / "config.json").read_bytes()).hexdigest()
    from hf_int4_g16_xpu.gptq_family import QUANTIZER, _solver_code_sha256
    assert ck["pins"] == {"architectures": json.loads((gemma["src"] / "config.json").read_text())["architectures"],
                          "num_layers": 2, "config_sha256": config_sha, "device_type": "cpu",
                          "quantizer": QUANTIZER, "code_sha256": _solver_code_sha256(),
                          "wt_eval_sha256": corpus_meta["wt_eval_sha256"], "code_eval_sha256": corpus_meta["code_eval_sha256"]}
    assert ck["guard"]["guard_diag_floor"] == gptq_family.GUARD_DIAG_FLOOR
    assert ck["guard"]["damp_by_group"] == gptq_family.DAMP_BY_GROUP


@pytest.mark.parametrize("key,wrong", [("architectures", ["SomethingElse"]), ("num_layers", 3), ("config_sha256", "0" * 64),
                                       ("device_type", "xpu"), ("wt_eval_sha256", "1" * 64), ("code_eval_sha256", "2" * 64)])
def test_resume_refuses_every_changed_pin(gemma, finished_stage, key, wrong):
    _edit_resume(finished_stage, lambda ck: ck["pins"].__setitem__(key, wrong))
    with pytest.raises(ValueError, match=rf"resume file pins differ.*{key}"):
        _resume(gemma, finished_stage)


def test_resume_refuses_a_file_without_pins(gemma, finished_stage):
    _edit_resume(finished_stage, lambda ck: ck.pop("pins"))
    with pytest.raises(ValueError, match="resume file pins differ.*predates"):
        _resume(gemma, finished_stage)


def test_resume_refuses_different_eval_rows_with_the_same_calibration_rows(gemma, finished_stage, tmp_path):
    corpus = torch.load(gemma["corpus"], weights_only=True)
    corpus["wt_eval_rows"] = np.random.default_rng(99).integers(0, VOCAB, (4, 512)).tolist()
    corpus["meta"]["wt_eval_sha256"] = sha_ids(corpus["wt_eval_rows"])
    other = tmp_path / "other-corpus.pt"
    torch.save(corpus, other)
    with pytest.raises(ValueError, match="resume file pins differ.*wt_eval_sha256"):
        _resume(gemma, finished_stage, other)


def test_resume_refuses_a_changed_diag_floor(gemma, finished_stage, monkeypatch):
    monkeypatch.setattr(gptq_family, "GUARD_DIAG_FLOOR", 1e-4)
    with pytest.raises(ValueError, match="guard settings"):
        _resume(gemma, finished_stage)


def test_resume_refuses_changed_group_damping(gemma, finished_stage, monkeypatch):
    monkeypatch.setitem(gptq_family.DAMP_BY_GROUP, "mlp_in", 0.2)
    with pytest.raises(ValueError, match="guard settings"):
        _resume(gemma, finished_stage)


def test_resume_with_every_pin_unchanged_is_accepted(gemma, finished_stage):
    _, again = _resume(gemma, finished_stage)
    assert again["results"] == gemma["res"]["results"]


# ---------------------------------------------------------------------------
# v0.4.0: a scaled embedding without its scale fails closed (audit finding 4)
# ---------------------------------------------------------------------------
def test_embed_scale_of_returns_the_scale_none_for_plain_embeddings_and_raises_on_a_missing_one():
    from hf_int4_g16_xpu.calibration import embed_scale_of

    class ToyScaledWordEmbedding(nn.Embedding):
        pass

    scaled = ToyScaledWordEmbedding(4, 2)
    scaled.scalar_embed_scale = 53.07
    assert embed_scale_of(scaled) == 53.07
    assert embed_scale_of(nn.Embedding(4, 2)) is None  # Llama, Qwen: no scale, nothing to apply
    assert embed_scale_of(None) is None  # a shell without embed_tokens
    with pytest.raises(ValueError, match="ToyScaledWordEmbedding has no scalar_embed_scale"):
        embed_scale_of(ToyScaledWordEmbedding(4, 2))


def test_the_quantizer_refuses_a_gemma_run_whose_embedding_lost_its_scale(gemma, tmp_path, monkeypatch):
    from transformers.models.gemma4 import modeling_gemma4

    cls = modeling_gemma4.Gemma4TextScaledWordEmbedding
    original = cls.__init__

    def init_without_scale(self, *args, **kwargs):
        original(self, *args, **kwargs)
        del self.scalar_embed_scale

    monkeypatch.setattr(cls, "__init__", init_without_scale)
    with pytest.raises(ValueError, match="scalar_embed_scale"):
        quantize(gemma["src"], tmp_path / "stage", gemma["corpus"], "--min-expert-tokens", str(gemma["threshold"]))
