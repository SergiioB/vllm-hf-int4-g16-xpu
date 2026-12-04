# XeBit (`vllm-hf-int4-g16-xpu`)

> **Official Format Family & Naming (`XeBit4`, `XeBit3`, `XeBit<X.Y>m` native Level-Zero live in `v0.8.0`; `XeBit2.5`/`XeBit2` roadmap):** [`docs/XEBIT-FORMAT.md`](docs/XEBIT-FORMAT.md)
> **Standalone Native Xe2 Engine (`xe-serve v0.2.0`, up to `152.2 tok/s` on 1× B70 with `XeBit3.6m` + `DFlash-2`):** [`SergiioB/xe-serve`](https://github.com/SergiioB/xe-serve)
> **Full Technical Report (12-family study, BiasCorr, KV compression, & live Dense + MoE serving):** [`docs/TECHNICAL-REPORT.md`](docs/TECHNICAL-REPORT.md)
> **Have an Arc Pro B50 / B60 / B65 / B70 (or 4×/8× rig)?** Help expand hardware coverage and submit a PR via [`docs/COMMUNITY-TESTING.md`](docs/COMMUNITY-TESTING.md) and [`community-reports/TEMPLATE.md`](community-reports/TEMPLATE.md).

An out-of-tree vLLM quantization plugin for **XeBit** (**`XeBit4`** / `hf_int4_g16`, **`XeBit3`** / `xebit3_g16/1`, and mixed **`XeBit<X.Y>m`** / `xebit_mixed/1`) weights on Intel Arc Xe2 GPUs (**Arc Pro B50 / B60 / B65 / B70**, `bmg_g31` & `bmg_g21`). It includes the BF16 converter, Full-H GPTQ quantizer (dense & MoE), Triton and 0-spill native Level Zero kernels (`XeBit4` & `XeBit3`), Xe2 TurboQuant KV attention, and tests. It is a community plugin and is not part of upstream vLLM.

*Backward compatibility:* existing `HF-INT4-G16` checkpoints and `quant_method: "hf_int4_g16"` remain 100% supported; `v0.7.0+` registers `"xebit"`, `"xebit4"`, and `"xebit3"` alongside `"hf_int4_g16"`.

### Public XeBit3 / XeBit3.6m Checkpoints (Hugging Face)

- [`SergiioB/Qwen3.8-27B-XeBit3.6m`](https://huggingface.co/SergiioB/Qwen3.8-27B-XeBit3.6m) (`d8abebb36c491cf5e1fa6a28b585dfd4fb688a9d`) — mixed `xebit_mixed/1` (`3.595 bpw`, `10.19 GiB` decoder, beats 4-bit `GPTQ-G128` on both WT2 and Code KL; `--quantization xebit`)
- [`SergiioB/Qwen3.8-27B-XeBit3`](https://huggingface.co/SergiioB/Qwen3.8-27B-XeBit3) (`dbb977dd21ab83a457cf7f6b6daa77ea2ee3f5dc`) — pure `xebit3_g16/1` (`3.255 bpw`, `9.23 GiB` decoder; `--quantization xebit3`)
- [`SergiioB/Qwen3.8-27B-DFlash2-XeBit4`](https://huggingface.co/SergiioB/Qwen3.8-27B-DFlash2-XeBit4) (`a07cab35a0b0b641d12245f68fb91fe7a9317143`) — `XeBit4` DFlash-2 speculative drafter + `lm_head_hfg16_int4_k32768.safetensors` for [`xe-serve`](https://github.com/SergiioB/xe-serve)

## Requirements

- `vllm/vllm-openai-xpu:v0.31.0` (image id `95ac815038c4`; Python 3.12.3, `torch 2.14.0+xpu`, `triton 3.8.0+xpu`, `transformers 5.17.0`; `transformers 5.19+` also supported for converter/GPTQ since `v0.5.3`)
- Intel Arc Xe2 GPU(s): verified on 1×/4× **Arc Pro B70** (`bmg_g31`), 1× **Arc Pro B65** (`bmg_g31`), 2× **Arc Pro B60** (`bmg_g21`), and kernel-verified on 1× **Arc Pro B50** (`bmg_g21`); see [`community-reports/README.md`](community-reports/README.md).
- Dense or MoE checkpoints. MoE runs on one GPU, with expert parallelism (`--enable-expert-parallel`), or with block-aligned tensor parallelism; see [MoE](#moe-routed-experts).

## Install

```bash
pip install --no-deps --no-build-isolation -e .
```

This registers the `vllm.general_plugins` entry point, so the API server and the engine workers load the quantization methods `hf_int4_g16`, `xebit`, `xebit4`, and `xebit3` (covering `XeBit4`, `XeBit3`, and per-module mixed `XeBit<X.Y>m` checkpoints under one fail-closed loader). On first use, the native extension compiles into `hf_int4_g16_xpu/.torch_ext_build/`.

## Convert a BF16 Checkpoint

The input and output folders are positional arguments.

```bash
python3 convert_hf_int4_g16.py \
  /path/to/Qwen3.8-27B-bf16 \
  /path/to/Qwen3.8-27B-HF-INT4-G16-BC \
  --biascorr --cal-mode mixed_train --biascorr-tokens 1024 \
  --max-shard-gib 3.0
```

`--cal-mode mixed_train` needs the `datasets` package and the `Salesforce/wikitext` dataset. On one B70, converting `Qwen3.8-27B` took 691.7 s with 10.9 GiB peak host RSS and 2.38 GiB peak calibration VRAM.

`--packed-from DIR` writes precomputed packed tensors instead of rounding each weight to nearest (RTN). `DIR` holds the layer files that [`quantize_gptq.py`](#full-h-gptq-checkpoints-v2) writes. Each layer file stores, for every projection, `q_pack`, `u_pack` and `d_row` (for a routed-expert matrix `<ns>.<e>.<proj>`: `qweight`, `scales` and `scale_super`), plus, in its metadata, the SHA-256 of the exact BF16 source weight it was solved from (`src_sha256`), the SHA-256 of the three packed tensors (`packed_sha256`), the Hadamard block (`had_block`), the quantizer's `solver_mode` and the `format_version`. The converter refuses to export when:

- a source weight's bytes differ from that digest (tampered or different model revision),
- a source linear has no packed solution, or a packed solution has no source linear,
- a layer file has another `had_seed` than the converter, lacks a digest, a `had_block` or a scale tensor, or holds a tensor of the wrong shape or dtype,
- the layer files' `format_version` is not the one this export writes (`hf_int4_g16/2` as soon as a Had64 projection or a routed-expert bank exists, else `hf_int4_g16/1`), or they disagree with each other,
- a packed tensor was edited after the solve (`packed_sha256` differs), or a projection's `had_block` differs from the one its weight width needs,
- a layer file is a symbolic link or resolves outside `DIR`,
- `--biascorr*` is also set.

When the layer files hold the RTN solution, the export equals the RTN export except for a `"quantizer"` entry in `quantization_config.json` and `config.json` (`tests/test_packed_from.py`).

Every export also writes `tensor_sha256_manifest.json`: schema `hf_int4_g16_tensor_sha256/1`. For each tensor it lists the name, shard file, safetensors dtype (`BF16`, `F32`, `I16`, `I32`), shape, `numel`, `payload_nbytes` and the SHA-256 of its raw bytes. A `files` section lists the SHA-256 and size of every other file in the folder (`config.json`, `quantization_config.json`, the index, tokenizer and template files), so a changed `had_seed` or tokenizer is detected too; only the manifest itself and the conversion report are left out. The cookbook's `tools/eval-diff/verify_public_hf_checkpoint.py` reads the same schema without torch. The exporter hashes the shards after writing them, checks that every `d_row` is finite and positive, and unpacks and repacks every `q_pack`/`u_pack` pair (the bits must round-trip, and a second, independent decoder must agree). The manifest records how many tensors passed each check. Anyone can verify a downloaded or rebuilt checkpoint:

```bash
python3 -m hf_int4_g16_xpu.tensor_manifest /path/to/checkpoint --pack-unpack
```

It exits 1 and names the tensor when a digest, shape, dtype, shard or the tensor set differs from the manifest. The manifest does not change any format: `hf_int4_g16/1` and `/2` tensors and configs are byte-identical to 0.2.0 output (checked on a Had128 and a Had64 tiny checkpoint).

For MoE checkpoints the converter quantizes the routed experts too. It reads three source layouts: per expert (`experts.{e}.{gate,up,down}_proj.weight`), fused 3D (`experts.gate_up_proj`, `experts.down_proj`, with or without `.weight`), and GraniteMoE `block_sparse_moe.{input,output}_linear.weight`. It stops on an expert tensor it does not recognize, on a missing expert, and when the expert count differs from `config.json`. Routers stay in the source dtype. To keep the experts in BF16, append `experts` to `--skip-patterns`. The opt-out covers a whole expert bank: a pattern that matches any of the bank's keys, or its `.experts` namespace (also for GraniteMoE's `block_sparse_moe` names), keeps every tensor of that bank unchanged. Opted-out banks do not need widths on the Hadamard grid.

| `--biascorr-scope` | Corrections written |
|---|---|
| `none` (default without `--biascorr`) | None |
| `shared_only` (default with `--biascorr`) | Every dense linear, including shared MLPs. No expert. |
| `all_experts` | Dense linears and every routed expert. An expert that received no calibration token gets zeros. |

**Warning for instruct (`-it`) models:** the default raw-text BiasCorr calibration failed our out-of-domain chat KL gate on `google/gemma-4-26B-A4B-it` (`+0.044` OOD KL, CI crossing zero), even though it passed WT2 and Code. Gate instruct checkpoints on chat-format evaluation before shipping BiasCorr.

`--cal-chat-template` (off by default, needs BiasCorr) renders each calibration text block as one user turn: `tokenizer.apply_chat_template([{"role": "user", "content": block}], tokenize=False, add_generation_prompt=True)`. The template writes its own special tokens. Position 0 (the BOS, where the template has one) is excluded from the means as always. The other template tokens are included. With `mixed_train` the two rows must have one length, so the converter may trim up to 64 content tokens from the end of a block. It fails if the tokenizer has no `chat_template`. `config.json` records `quantization_config.calibration.cal_chat_template`, and the conversion report records `cal_chat_template`. In direct served-kernel gating on `google/gemma-4-26B-A4B-it` (`Exp 21`), `--cal-chat-template` fixed the raw-text OOD chat failure (`-22.9%` PASS) and passed WikiText-2 (`-20.3%` PASS) and `-b` controls, but missed the Code 95% CI upper bound by `+0.00073` on the served GPU kernels (`[-0.04884, +0.00073]`, while simulated math passed `[-0.05385, -0.00723]`). Always gate any `--cal-chat-template` checkpoint on the actual served GPU kernels before publishing.

Streaming calibration covers `full_attention`, `linear_attention` and `sliding_attention` layers, including Gemma-4 text. It does not cover Mamba layers or per-layer embeddings, so GraniteMoeHybrid converts with scope `none` only.

## Block Size and Format Version

The Hadamard block follows from each projection's input width `K`: 128 when `K % 128 == 0`, otherwise 64 when `K % 64 == 0`. Every block of a Had64 projection is 64 wide. Other widths cannot be represented: dense linears stay in BF16, and the converter refuses such experts.

| Format | Contents | Loads in |
|---|---|---|
| `hf_int4_g16/1` | Dense `XeBit4`, Had128 only. Same bytes as 0.1.0 writes. | `0.1.0+` |
| `hf_int4_g16/2` | `XeBit4` with any Had64 projection or packed MoE experts. | `0.2.0+` |
| `xebit3_g16/1` | Dense `XeBit3` (`3.255 bpw`, zero-waste `2b+1b` split, Had128/Had64). | `0.7.0+` (Triton), `0.8.0+` (native L0) |
| `xebit_mixed/1` | Per-module mixed `XeBit4` + `XeBit3` (e.g. `XeBit3.6m`, Had128/Had64). | `0.7.0+` (Triton), `0.8.0+` (native L0) |

A `/2` manifest must carry exactly `"had_block_rule": "per projection: 128 if K % 128 == 0 else 64"` and no top-level `hadamard_block`. Per-module entries carry `had_block` only. Integer fields must be JSON integers: `64.0` and `true` are rejected. Another block schedule, such as Had128 blocks with a Had64 tail, needs a new format version.

Expert tensors are `<ns>.{e}.{gate_proj,up_proj,down_proj}.{qweight,scales,scale_super,bias_corr}`. `qweight`, `scales` and `scale_super` hold the same data as `q_pack`, `u_pack` and `d_row`. The names follow vLLM's `RoutedExperts` parameter mapping. `scale_super` is not called `super_scales` because vLLM 0.31's GraniteMoeHybrid loader only remaps expert names from a fixed suffix list.

## Gemma-4 and GraniteMoeHybrid Dense Layers

- Gemma-4 with `attention_k_eq_v` ships no `v_proj` in its full-attention layers. vLLM delivers `k_proj` twice, for the K and V partitions, and the plugin loads both from the one packed tensor. It does this only for layers the model config declares as `attention_k_eq_v` full attention, and there the manifest must hold exactly `q_proj` and `k_proj`. Anywhere else a missing `v_proj` is an error.
- vLLM 0.31 asks for GraniteMoeHybrid Mamba layers under the prefix `mixer`, but the checkpoint says `mamba`. The plugin applies this alias only when the model type is `granitemoehybrid`, and rejects a manifest that has both names.

## MoE Routed Experts

vLLM keeps routing and shared experts. `HFInt4G16MoEMethod` runs the routed experts:

- Routing is read on the device, never on the host, so the forward stays correct when vLLM replays an XPU graph with new routing. Batches of up to 15 tokens run one (token, slot) kernel launch per GEMM. From 16 tokens on, native BF16 batches bucket the pairs by expert on the device, rotate each activation row once, and apply each unpacked 64-wide weight panel to up to 16 token rows. The choice depends only on the token count. From v0.5.0 the grouped path runs on INT8 XMX through Digit-DPAS (see [Digit-DPAS](#digit-dpas-prefill)), so it is close to the pair path but no longer bit-identical. `HF_INT4_G16_MOE_DIGIT_DPAS=0` restores the 0.4.x SIMT grouped kernel, which is bit-identical to the pair path. The bucket buffers live in an opaque descriptor bound to the pair count, expert count and device, and the grouped GEMM rejects it for any other batch.
- Expert ids outside `[0, E)` contribute zero. `int64` ids are masked before they are narrowed to `int32`. Activations and router weights must be BF16, FP16 or FP32.
- The gate/up output is rounded to BF16. The activation (`silu`, `gelu` or `gelu_tanh`) is computed in FP32. Each expert output stays FP32 until the weighted sum, which is cast to BF16 once.
- Experts always run W4A16. `HF_INT4_G16_MODE=w4a8` is an error for a MoE model. `auto` applies W4A8 to dense layers only.
- vLLM does not track every missing weight for quantized models, so the plugin checks coverage itself. An expert layer with no `moe_modules` entry must have a complete full-precision bank in the checkpoint. GraniteMoE's `input_linear.weight` and `output_linear.weight` count only under their raw `block_sparse_moe` names, never under an `.experts` namespace. A packed bank may hold nothing but packed tensors, including tensors that only a shard header lists. Before the first forward, every packed dense and expert module in the manifest must have been bound to a layer and processed. The one exception is the K/V tensors that vLLM itself drops for Gemma-4 KV-shared layers.

Multi-GPU (v0.5.0):

- Expert parallelism (`--enable-expert-parallel`) gives each GPU whole experts, so no Hadamard block is split. Use it for Gemma-4-26B-A4B: its `I = 704` splits into 352 under TP=2, and 352 is not a multiple of Had64.
- Tensor parallelism shards `w13` by output column and `w2` by input row, only when each shard of `I` is a multiple of its Hadamard block. Otherwise the load fails and names `--enable-expert-parallel`. Only rank 0 adds `w2.bias_corr`, and the layer refuses to load if vLLM would skip the final all-reduce.
- Dense row-parallel layers whose `K` shard is not block-aligned (Gemma-4 `K = 2112` at TP=2) give each rank a whole number of Hadamard blocks of `K` (uneven when needed). Each rank gathers the full input, takes its `K` slice, and vLLM's all-reduce sums the partial outputs.

The method raises an error for data, pipeline-context or sequence parallelism above 1, EPLB, expert biases, non-gated activations (NemotronH), SwiGLU clamp variants and `apply_router_weight_on_input`.

## Full-H GPTQ Checkpoints (v2)

RTN rounds every weight on its own. The GPTQ path solves each layer against calibration activations, one layer after another, so the error of earlier quantized layers is part of the input to later ones. It writes the same packed layout as the RTN converter (`hf_int4_g16/1` for dense Had128 models, `hf_int4_g16/2` once a projection is Had64 or the model has routed experts), so the plugin and the kernels do not change.

Method: full-Hessian uncentered GPTQ in the rotated basis (sign flips, then the projection's Hadamard block: 128 when `K % 128 == 0`, else 64). FP64 Hessians, damping by projection group (`attn_in` 0.05, `attn_out` 0.05, `mlp_in` 0.10, `mlp_down` 0.35), GPTQ block size 128. The 4-bit group-scale code is chosen per 16-weight group, and `d_row` comes from RTN. A projection whose `K` fits neither block, a router, and anything matching `--skip-patterns` (default: the converter's) stay BF16. Supported source families: Qwen3.5 text (hybrid GDN), Llama-style dense decoders, and the routed-MoE families Gemma-4 text (sliding and full attention, `attention_k_eq_v`, dense MLP plus experts, logit softcap), OLMoE, Qwen3-MoE and Qwen3.5-MoE (shared expert included).

Stability guard: every projection is checked against RTN before its GPTQ solution is kept. The solution must be finite, its exact undamped Hessian loss `tr((W-Q) H (W-Q)^T)` must not exceed RTN's, and its weight SQNR (dB) must not be more than 10 dB below RTN's. The default damping passes on healthy layers and then gives the same bytes as before the guard. A failing projection retries with per-channel damping (`diag(H) *= 1 + d`, `d` = 0.10, 0.35, 1, 3, plus a `1e-6` floor), then isotropic damping 1, 3, 10, and keeps the first candidate that passes; if none does, it keeps its RTN tensors. The outcome is recorded per projection in `v2_gptq_kl.json` (`layer_logs.*.stability`: `solver_mode`, `rtn_w_sqnr_db`, `gptq_w_sqnr_db`, `loss_ratio_vs_rtn`, every attempt) and in each layer file's metadata (`<prefix>.solver_mode`), and the run prints a `[GUARD]` line for every escalation or fallback.

Routed experts: every expert gets its own Hessians from the calibration tokens routed to it, position 0 of each sequence excluded. `gate_proj` and `up_proj` share `H_in[e]` (`H x H`); `down_proj` has `H_down[e]` (`I x I`), taken on `act(gate(x)) * up(x)` from the BF16 weights. Each expert goes through the same stability guard as a dense projection, with the `mlp_in` damping for gate and up and the `mlp_down` damping for down. An expert with fewer than `--min-expert-tokens` routed tokens is written as RTN with `solver_mode = rtn_cold_expert`, because a Hessian of rank below that count fits noise, and the stability guard cannot see it (it judges a candidate on the same Hessian). The default is `auto`: `max(64, expert hidden size)`, which is 2816 for Gemma-4-26B-A4B, the token count at which `H_in` can have full rank. Pass an integer to override it (`--min-expert-tokens 64` was the 0.3.x default and keeps experts with 64 to 2815 tokens in GPTQ); the resolved number, not the word, is what the resume file pins and what the layer metadata records (`min_expert_tokens`); `min_expert_tokens_setting` (`auto` or the integer you passed) is recorded in `v2_gptq_kl.json` alongside `layer_logs.*.experts.*` (`layer_logs.*.experts.*.cold_experts`, `solver_modes`, routed-token min and max). Host memory for the expert Hessians of one layer is at most `E * (H^2 + I^2) * 8` bytes in FP64 and falls as the experts are solved; Gemma-4-26B-A4B (`E = 128`, `H = 2816`, `I = 704`) needs 8.04 GiB for that, plus 4.02 GiB of FP32 partial sums on the device (arithmetic from the config, not measured on the real model). The closed loop uses the real routing of the already quantized layers; the W4A8 arm runs every expert matmul through the live int8 path.

Every calibration and eval row starts with the tokenizer's BOS when the tokenizer has one (0.4.1). Gemma-family tokenizers do not add BOS on `encode`, and without it the model is out of distribution: the 0.4.0 Gemma-4-26B-A4B corpus had no BOS, and its BF16 reference scored WikiText-2 perplexity 723, with RTN "beating" BF16. `quantize_gptq.py` now refuses calibration, eval and chat rows that do not start with the BOS of the tokenizer in `--bf16-dir` and names the row set. Rebuild any 0.4.0 corpus for a tokenizer with a BOS (Gemma, Llama-style) with this version. Tokenizers without a BOS (Qwen) get the same rows as before, byte for byte. `meta.row_prefix_ids` records the prefix.

`--chat-eval FILE` adds a third KL domain, `ood_chat`, from a standalone file of chat-templated rows (`{"ood_chat_eval_rows": [[ids] x n], "meta": {"ood_chat_eval_sha256": ...}}`, any number of 512-token rows). The pinned corpus is not touched, so its digests stay valid. Build the file with `python3 build_gptq_corpus.py "$BF16" chat_eval.pt --corpus corpus.pt --chat-prompts conversations.jsonl --chat-rows 8`: each row starts at a conversation boundary, and a row that shares a 6-gram with the calibration rows is an error (the quantizer recomputes that check on every run). Raw-text calibration can look fine on WikiText and code and still fail on chat prompts, so gate a chat model on this domain. The resume file pins the guard settings (including the diagonal floor and the per-group damping), the model (architectures, layer count, `config.json` digest), the device type, the digests of the wt2 and code eval sets and, for MoE or chat runs, `--min-expert-tokens`, the domains, the chat file's digest and `--skip-patterns`; a resume that differs in any of them raises `ValueError` and names the pin. A resume file written by 0.3.x has no pins and is refused: start a new stage dir. A Gemma-family scaled embedding without its `scalar_embed_scale` also raises, instead of running unscaled.

You need: the pinned image above with one B70 passed through, the BF16 source checkpoint (`config.json`, tokenizer files, `model.safetensors.index.json`, shards), and the `wikitext-2-raw-v1` parquet files (`train-*.parquet`, `test-*.parquet`) from the `Salesforce/wikitext` dataset. Plan for about 0.6x of the BF16 size in free disk on top of the source (layer files, resume file and the export; inferred from a 33B plan, not measured on this version). Hessians are FP64 `K x K` per projection group (accumulated in FP32 on the device for 8 micro-batches, then added to the FP64 host Hessian): 3.9 GB at `K = 22016`. The Exp 19-Full run on `Qwen3.8-27B` peaked at about 30 GiB host RSS; this packaged version has not been re-measured on a real model. The stability guard adds an FP32 `K x K` copy of the Hessian on the device for the life of each group (`K * K * 4` bytes, 1.94 GiB at `K = 22016`), plus one more `K x K` FP32 factor once a projection escalates (inferred from the tensor shapes, not measured).

```bash
BF16=/path/to/model-bf16 WT2=/path/to/wikitext-2-raw-v1 WORK=/path/to/workdir   # run inside the image

# 1. Corpus: 256 prose + 256 code rows of 512 tokens, 4 + 4 held-out eval windows, no shared 6-grams.
#    CPU only. The code rows come from the interpreter's standard library: use the pinned image's Python.
#    Pass --chat-template for instruction-tuned checkpoints (such as Gemma-4 -it) whose raw-text PPL is off-distribution.
python3 build_gptq_corpus.py "$BF16" "$WORK/corpus.pt" --wt2-dir "$WT2" [--chat-template]

# 2. Solve. Writes $WORK/stage/v2_gptq_layers/layer_*.safetensors and v2_gptq_kl.json. Resumable: rerun the same line.
python3 quantize_gptq.py --bf16-dir "$BF16" --stage-dir "$WORK/stage" --corpus "$WORK/corpus.pt"

# 3. Export. Refuses on any source/solution mismatch (see --packed-from above).
python3 convert_hf_int4_g16.py "$BF16" "$WORK/model-HF-INT4-G16-GPTQ" \
  --packed-from "$WORK/stage/v2_gptq_layers" --max-shard-gib 3.0

# 4. Verify the export against its own manifest.
python3 -m hf_int4_g16_xpu.tensor_manifest "$WORK/model-HF-INT4-G16-GPTQ" --pack-unpack

# 5. Serve (see Serve below), then compare served perplexity with the offline arm. Exit 1 if it differs by more than 1%.
python3 tools/served_ppl_check.py --base http://127.0.0.1:8091 --corpus "$WORK/corpus.pt" \
  --kl "$WORK/stage/v2_gptq_kl.json" --arm V2_GPTQ_W4A16 --out "$WORK/served_ppl.json"
```

`v2_gptq_kl.json` scores `RTN_W4A16`, `V2_GPTQ_W4A16`, `V2_GPTQ_W4A8` and the BF16 reference (plus `V2_GPTQ_AUTO` on MoE models: dense W4A8 + experts W4A16, matching live `HF_INT4_G16_MODE=auto` serving) with KL, perplexity, top-1 agreement and paired 32-token block-bootstrap intervals. For `served_ppl_check.py` under `HF_INT4_G16_MODE=auto`, pass `--arm V2_GPTQ_W4A8` on dense models and `--arm V2_GPTQ_AUTO` on MoE models. Token ids depend on the tokenizer, so KL numbers compare only within one model family.

What has been run for this path: a tiny random Llama and a tiny random Qwen3.5 model end to end on CPU (corpus, solve, export, manifest; `tests/test_gptq_family_cpu.py`), and the solve is bit-identical to the research script it was packaged from (layer files, KL scoreboard and per-token KL on the tiny Llama). Tiny random Gemma-4, OLMoE, Qwen3-MoE and Qwen3.5-MoE models end to end on CPU (`tests/test_moe_gptq_cpu.py`): solve, `hf_int4_g16/2` export, manifest and the standalone verifier; the BF16 reference stream equals a plain transformers forward of the whole model (Gemma-4 and OLMoE). Not run: any real model through this packaged path, any real MoE model, the GPU solve of this packaged version, and a served run of its output. Nanbeige4.3-33B (`K = 22016` in `down_proj`, which the native kernels now accept) is the first planned real family; no number for it exists yet.

## DFlash2 Draft Models

A DFlash draft checkpoint quantized as `hf_int4_g16` loads through the same plugin. vLLM numbers the draft's layers after the target's (`model.layers.64` to `model.layers.68` for the 64-layer Qwen3.8-27B target) while the checkpoint holds `layers.0` to `layers.4`. The plugin reads `num_target_layers` from the draft config when its `architectures` name a DFlash model and maps each runtime layer back to the checkpoint layer. It raises instead of guessing when `num_target_layers` is missing or not a positive integer, when a prefix names a layer below the offset, and when the checkpoint already holds the runtime layer number. Modules outside `layers.<n>` (`fc`, `norm`) are not shifted. Before this, the stock plugin claimed none of the draft's packed modules and the coverage check refused to start. The config-level tests need no GPU (`tests/test_vllm_plugin_dflash2_offset.py`); whether vLLM instantiates a whole DFlash2 draft from these weights needs the XPU and has not been run by this package.

## Reduced-Vocabulary Draft Head (opt-in)

A speculative-decoding drafter only proposes tokens, so its `lm_head` can be a cheaper copy. `build_draft_head.py` packs `K` chosen rows of the target's BF16 `lm_head` in `hf_int4_g16` together with `id_map`, the full-vocabulary token id of each row. For Qwen3.8-27B (32,768 of 248,320 rows, hidden 5120) one draft step reads 89,260,032 bytes instead of 335,544,320 (BF16, same rows) or 2,542,796,800 (BF16, full head). The target's BF16 `lm_head` is only read, never quantized or modified: verification and the emitted tokens do not change; only the proposals do.

```bash
python3 build_draft_head.py build  --model-dir /path/to/model-bf16 --vocab-file draft_vocab.txt --out draft_head.safetensors
python3 build_draft_head.py verify --artifact draft_head.safetensors --model-dir /path/to/model-bf16 [--full]
```

`draft_vocab.txt` holds the token ids to keep, whitespace separated, sorted, unique, at least 1,024. In Python: `build_reduced_head`, `load_reduced_head`, `check_against_lm_head` and `attach_reduced_head` in `hf_int4_g16_xpu.draft_head`; the returned `ReducedInt4DraftHead` gives full-vocabulary logits that are `-inf` outside `id_map` (`__call__`), reduced logits, and `top_candidates(h, k)` as full-vocabulary ids. Every mismatch raises `ValueError`: unknown or missing tensors, wrong dtype or shape, an `id_map` that is unsorted, duplicated, out of range or does not match its digest, another Hadamard seed, a non-positive or non-finite `d_row`, a fingerprint from another `lm_head`, reduced rows that differ from the live rows `id_map` names, packed columns that differ from a fresh quantization of the fingerprinted rows, and a logit probe below cosine 0.98. The quick check samples ten rows; `--full` (or `full=True`) re-quantizes every row and catches an edit anywhere. The pack of any row equals the same row of a full-head quantization bit for bit; `--full` re-quantizes every row and verifies every packed column. Hooking the head into a particular vLLM drafter (which proposal path calls it) is engine code that this package does not ship; the tests cover the files and the CPU reference math, not kernel speed or acceptance.

## Serve

```bash
HF_INT4_G16_MODE=auto \
vllm serve /path/to/Qwen3.8-27B-HF-INT4-G16-BC \
  --served-model-name default \
  --host 127.0.0.1 --port 8091 \
  --max-model-len 36864 --max-num-seqs 96 \
  --gpu-memory-utilization 0.90 --trust-remote-code
```

| Variable | Values | Effect |
|---|---|---|
| `HF_INT4_G16_MODE` | `w4a16` (default), `auto`, `w4a8` | `auto` uses native W4A16 for batch sizes 1 to `HF_INT4_G16_DECODE_MAX_M` (4 by default) and native INT8 DPAS W4A8 above that. W4A8 rounds activations to INT8. `w4a16` runs batches 1 to 8 on the native decode and batches above 8 on the native tiled kernel (Digit-DPAS by default). Read at every call since v0.5.0, so a warm compile cache cannot replay another boot's mode. |
| `HF_INT4_G16_DECODE_MAX_M` | `4` (default), `8` | Largest batch that `HF_INT4_G16_MODE=auto` runs as W4A16 decode. This variable only affects `auto`: forcing `HF_INT4_G16_MODE=w4a16` always uses the native decode up to `M = 8`, whatever this value is. `4` is the 0.2.0 policy. `8` is an opt-in: at M = 8 the W4A8 DPAS kernel is faster than the 8-row W4A16 decode (164 µs against 253 µs per call in the Phase A kernel measurement). Any other value raises `ValueError` when the first layer loads. To go back to 0.2.0 behavior, unset it. |
| `HF_INT4_G16_BACKEND` | `auto` (default), `native`, `triton` | `auto` falls back to Triton when the native kernels cannot run a layer and logs the cause once per layer shape. `native` raises instead. `triton` runs the reference kernels. |
| `HF_INT4_G16_BIASCORR_MODE` | `default`, `off`, `neg_zero` | Load the stored `.bias_corr` tensors, skip them, or load `-0.0f` for a bit-identity check. Dense layers read `off` at every call since v0.5.0; `neg_zero` rewrites the tensors at load. |
| `HF_INT4_G16_DIGIT_DPAS` | `1` (default), `0` | Dense W4A16 batches above 8 rows: Digit-DPAS on INT8 XMX, or `0` for the SIMT tiled kernel. |
| `HF_INT4_G16_MOE_DIGIT_DPAS` | `1` (default), `0` | Grouped MoE (16 tokens and up): Digit-DPAS, or `0` for the SIMT grouped kernel, bit-identical to the pair path. |
| `HF_INT4_G16_XE2_TQ_ATTN` | `1` (default), `0` | Replace vLLM's TurboQuant attention backend with this plugin's Xe2 backend. Read once at plugin load. |
| `HF_INT4_G16_XE2_ROTATE_V` | `1` (default), `0` | Store V multiplied by the TurboQuant Hadamard and undo it on the attention output. Read once per attention layer at startup. |
| `HF_INT4_G16_XMX_TQ_DECODE` | `1` (default), `0` | Decode attention on the native XMX kernel (`turboquant_k8v4` and `turboquant_4bit_nc`), or `0` for the Triton decode. Read once per attention layer at startup. |
| `HF_INT4_G16_XE2_FAST_PREFILL` | `1` (default), `0` | Prefill attention over cached KV: native dequant and fused softmax kernels with BF16/FP16 scores, or `0` for the PyTorch path. |
| `HF_INT4_G16_ALLOW_UNREDUCED_ROW_TP` | unset (default), `1` | Lets a TP>1 layer with `bias_corr` load when vLLM skips its all-reduce. Set it only when something else sums the shards exactly once. |

For hybrid attention and linear-attention models on a 32 GiB card, set `--max-num-seqs 96` or lower.

Gemma-4-26B-A4B: from v0.5.0, serve with `--kv-cache-dtype turboquant_k8v4` for speed at depth (68.69 against 40.58 tok/s at 32K; see [Compressed KV Cache](#compressed-kv-cache-turboquant)). BF16 (`auto`) holds more tokens on this model. Never use `fp8`. On one B70 at 230 W with `vllm/vllm-openai-xpu:v0.31.0`, the same checkpoint decoded 58.18 tok/s at 7,271 prompt tokens with `auto` and 24.21 tok/s with `fp8` (n=3 each, same session, control repeated at 24.19). Prefill went from 386 to 611 tok/s. `HF_INT4_G16_BACKEND=auto` against `native` changed nothing (24.22 tok/s). Only the KV dtype differed between those arms, so the cost is in vLLM's fp8 KV path for this model, which runs on `TRITON_ATTN` (inferred from the arms; the kernel was not profiled).

## Digit-DPAS Prefill

Xe2 has INT8 matrix units (XMX) but the W4A16 path keeps 16-bit activations. Digit-DPAS runs those activations on the INT8 units:

1. Rotate the activation row with the layer's Hadamard, as before.
2. Quantize the row to int16 with one scale per row: `max|x| / 32639`.
3. Split each int16 into a high and a low int8 digit. Run two INT8 DPAS products against the INT4 weights.
4. Combine: `(256 * hi + lo) * row_scale * d_row + bias_corr`.

The int16 step keeps about 15 bits of each activation, so the result is close to W4A16 but not bit-identical. It is a Class 2 change: tests compare it with an FP64 oracle, not bit for bit. The row scale comes from the activations a GPU holds, so a row-parallel layer under TP>1 gives slightly different results from TP=1. It runs for dense W4A16 batches above 8 rows and grouped MoE batches from 16 tokens. Decode (1 to 8 rows) is unchanged. `HF_INT4_G16_DIGIT_DPAS=0` and `HF_INT4_G16_MOE_DIGIT_DPAS=0` turn it off.

Gemma-4-26B-A4B on one B70, BF16 KV, one request (n=3 median): TTFT at 8K went from 14.16 s to 12.03 s, at 32K from 190.13 s to 181.5 s. Decode did not change (92.2 tok/s at 0K). Served PPL on 8 × 4,096-token rows: 11.1113 off, 11.1005 on (−0.10%, 95% CI includes 0).

## Compressed KV Cache (TurboQuant)

vLLM 0.31 ships TurboQuant KV (`--kv-cache-dtype turboquant_k8v4` or `turboquant_4bit_nc`), but its attention backend has no sliding window, no `head_dim = 512` and no multimodal prefix, so Gemma-4 cannot use it. This plugin registers its own backend for the same KV layout:

- Sliding-window layers mask exactly and never read evicted blocks.
- `head_dim` 128, 256 and 512, GQA, logit softcap and `mm_prefix` (inclusive ranges as vLLM builds them; on sliding-window layers the window bounds each range, as vLLM does for Gemma-4).
- Attention sinks are not implemented: a model with sinks is refused at startup. Set `HF_INT4_G16_XE2_TQ_ATTN=0` to serve it on vLLM's TurboQuant backend.
- Prefill over cached KV dequantizes in fixed chunks into vLLM's shared workspace (one buffer pair of 4,096 tokens plus one block for all layers: 32.1 MiB with 8 KV heads at `head_dim` 256) and merges with log-sum-exp, instead of reserving `max_model_len` of BF16 KV.
- Decode runs on a native XMX kernel that packs the GQA heads of one KV head into one tile.
- V is stored multiplied by TurboQuant's Hadamard matrix and the output is multiplied by it once more. The matrix is symmetric and orthonormal, so this is exact in real arithmetic, and it spreads V outliers before 4-bit quantization.

How to read the PPL columns: each row is served PPL on 8 sequences of 4,096 tokens, scored only at positions 2,048 to 4,095. vLLM prefills in 2,048-token chunks, so only those positions attend over KV read back from the compressed cache; the first chunk sees fresh K and V. The change is against BF16 KV on the same positions, with a 95% block-bootstrap CI. PPL does not exercise the decode kernel; the needle tests and the kernel tests cover it.

One B70 at 230 W, one request, 256 greedy output tokens, n=3 medians, 32K maximum context.

**Gemma-4-26B-A4B** (BF16 KV fits 262,144 tokens, see below):

| KV cache | Decode tok/s at 0K / 8K / 32K | TTFT at 32K | PPL vs BF16 KV |
|---|---:|---:|---:|
| BF16 (`auto`) | 92.19 / 58.57 / 40.58 | 181.5 s | reference |
| `turboquant_k8v4`, V not rotated, Triton decode | 95.71 / 71.05 / 47.17 | 44.65 s | +0.77% [−0.49%, +1.92%] |
| `turboquant_k8v4`, V not rotated, XMX decode | 95.38 / 83.05 / 71.94 | 44.64 s | same as above |
| `turboquant_k8v4`, defaults | 90.04 / 78.93 / 68.69 | 44.90 s | −0.33% [−1.10%, +0.44%] |
| `turboquant_4bit_nc`, V not rotated | 87.37 / 72.45 / 60.64 | | +0.80% [−0.33%, +1.90%] |
| `turboquant_4bit_nc`, defaults | 83.87 / 70.01 / 58.84 | 45.08 s | −0.01% [−0.72%, +0.71%] |

- The XMX decode kernel is +52.5% at 32K against vLLM's Triton kernel (71.94 against 47.17 tok/s, V not rotated in both). At 128K it is 48.86 against 20.13 tok/s.
- Rotating V costs 4.5% to 5.6% of decode and lowers PPL by 1.09% on `k8v4` (CI excludes 0) and 0.80% on `4bit_nc`. It is on by default because the unrotated CI reaches +1.9% against BF16.
- TTFT at 32K drops from 181.5 s to about 45 s. BF16 KV runs on vLLM's `TRITON_ATTN` backend for this model and compressed KV runs on this plugin's prefill path, so this compares two attention implementations, not two KV formats.
- Compressed KV does not add capacity on Gemma-4. At a 262,144-token maximum, BF16 holds 447,574 tokens and `k8v4` 278,859 (vLLM's own count, same 10.2 GiB). vLLM 0.31 keeps the first two and last two layers at BF16 for TurboQuant, and layer 29 is a full-attention layer; why the total shrinks has not been isolated. Use compressed KV on Gemma-4 for speed at depth, not for context.

**Qwen3.8-27B** (hybrid linear attention; vLLM keeps no boundary layers at BF16 here):

| KV cache | KV tokens at 32K max | Decode tok/s at 0K / 8K / 32K | TTFT at 32K | PPL vs BF16 KV |
|---|---:|---:|---:|---:|
| BF16 (`auto`) | 96,779 | 31.92 / 30.61 / 28.19 | 15.58 s | reference |
| `turboquant_k8v4`, defaults | 227,651 | 31.22 / 29.70 / 26.01 | 16.85 s | +0.06% [−0.09%, +0.22%] |
| `turboquant_4bit_nc`, defaults | 313,636 | 30.74 / 27.66 / 21.37 | 16.97 s | −0.10% [−0.28%, +0.08%] |

**Nanbeige4.3-33B**: BF16 KV does not fit 32K on one card (6.5 GiB needed, 4.51 GiB free; vLLM's limit is 22,720 tokens). The BF16 reference below ran at a 16K maximum:

| KV cache | Decode tok/s at 0K / 8K / 32K | TTFT at 32K | PPL vs BF16 KV |
|---|---:|---:|---:|
| BF16 (`auto`), 16K max | 28.42 / 25.95 / — | — | reference |
| `turboquant_k8v4`, defaults | 26.99 / 23.96 / 18.25 | 25.92 s | +0.16% [−0.21%, +0.55%] |
| `turboquant_4bit_nc`, V not rotated | 26.65 / 21.67 / 14.01 | 26.08 s | +0.71% [+0.29%, +1.14%] |
| `turboquant_4bit_nc`, defaults | 26.00 / 21.30 / 13.79 | 26.33 s | +0.26% [−0.16%, +0.68%] |

**Long context, one B70.** One request, 256 greedy tokens (needle tests: 24), n=1:

| Model, KV, max context | Depth | Decode tok/s | TTFT | Needle |
|---|---:|---:|---:|---|
| Gemma-4, BF16, 262,144 | 128K | 23.72 | 3,288 s | not run |
| Gemma-4, `k8v4` defaults, 262,144 | 128K | 48.86 | 714.6 s | found at 32K and 128K |
| Gemma-4, `k8v4` defaults, 262,144 | 262,016 | 45.24 (24 tokens) | 2,948.8 s | found |
| Gemma-4, `k8v4`, Triton decode, 262,144 | 128K | 20.13 | 713.0 s | |
| Qwen3.8-27B, `4bit_nc` defaults, 262,144 | 128K | 10.94 | 117.7 s | found at 32K, 128K and 262,044 (prompt 261,950, TTFT 367.9 s) |
| Nanbeige4.3-33B, `4bit_nc` defaults, 65,536 | 65,020 | 9.35 | 76.5 s | found at 32K and 65,342 (TTFT 77.5 s) |

**Reproducibility.** Inside one boot, served scores repeat at every position (per-token NLL stored to 1e-5 nats; Qwen3.8-27B, `turboquant_4bit_nc`, two passes, every position). Across boots they can change at every position, including positions that never read the cache: five Qwen3.8-27B `turboquant_4bit_nc` boots gave five WikiText-2 PPL values from 7.88349 to 7.89234, and vLLM's own TurboQuant backend (`HF_INT4_G16_XE2_TQ_ATTN=0`) varies the same way. Two Qwen3.8-27B `turboquant_k8v4` boots agreed to 5 decimals but differed at 41 of 32,760 positions, one of two Nanbeige4.3-33B `turboquant_k8v4` boots differed at almost every position, and Gemma-4-26B-A4B repeat boots (BF16 KV and `k8v4`) matched at every position. Something set at boot changes; the cause has not been found. Every boot stayed inside the CIs above, so compare KV dtypes with paired CIs, not by bit equality of single boots.

**Per-item battery.** 26 greedy items (exact answers, code, 12 tool-call round trips, multi-turn, logprob probes), short prompts, one fresh boot per arm with the model's tool parser:

| Model | BF16 KV | `turboquant_k8v4` | `turboquant_4bit_nc` |
|---|---:|---:|---:|
| Gemma-4-26B-A4B | 20/26 | 19/26 (2 broken, 1 fixed) | 18/26 (2 broken) |
| Qwen3.8-27B | 22/26 | 22/26 (no change) | 22/26 (no change) |
| Nanbeige4.3-33B (BF16 at 16K) | 21/26 | 20/26 (1 broken) | 21/26 (no change) |

Every broken item still makes the exact tool call. On Gemma-4 the follow-up text leaves out a required value; on Nanbeige it writes `1,330.12` where the grader wants `1330.12`. Logprob probes agree on the top token at 8 of 8 positions in every pair. On Gemma-4 the BF16 arm runs vLLM's `TRITON_ATTN` and the TurboQuant arms run this plugin's backend, so that diff covers both changes. Receipts for every number in this section: [Gemma-4](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/blob/master/results/gemma4-26b-a4b/hf-int4-g16-v050-20261202/SUMMARY.md), [Qwen3.8](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/blob/master/results/qwen38-27b/hf-int4-g16-v050-20261202/SUMMARY.md), [Nanbeige4.3](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/blob/master/results/nanbeige43-33b/hf-int4-g16-v050-20261202/SUMMARY.md).

### Recommended KV cache per model

These come from one campaign on one B70 with greedy decoding. The cookbook publishes them as a candidate route: per-cell telemetry, model-card sampling, mean and tail KLD and boot-to-boot repeatability are still open.

| Model | KV cache | Why |
|---|---|---|
| Gemma-4-26B-A4B | `turboquant_k8v4` | Decode 1.7× at 32K and 2.1× at 128K over BF16; BF16 holds more tokens if you need them. |
| Qwen3.8-27B | `turboquant_k8v4`; `turboquant_4bit_nc` only past what `k8v4` holds | `k8v4` holds 227,651 tokens (counted at a 32K maximum; a 262K `k8v4` boot was not tried) at 7.7% decode cost; `4bit_nc` served 262,144 but decodes 24% slower than BF16 KV at 32K (18% slower than `k8v4`). |
| Nanbeige4.3-33B | `turboquant_k8v4` | BF16 stops at 22,720 tokens on one card. |

## Test

```bash
python3 -m pytest tests/ -q
```

The GPU tests skip without an XPU, and the plugin tests need vLLM. The 0.2.0 verification chain was 699 logged GPU passes plus 1 added Granite prefix-collision regression test (17/17 targeted rerun = 700 tests) on one B70 inside the image above. `tests/conftest.py` caps the test process at 0.55 of VRAM.

The tests that need no GPU (converter, `--packed-from`, tensor manifest, GPTQ on tiny models, native/Triton dispatch) run in the same image with no device passed through:

```bash
docker run --rm --network none -v "$PWD":/work -w /work -e PYTHONPATH=/work \
  --entrypoint python3 vllm/vllm-openai-xpu:v0.31.0 -m pytest tests -q
```

The 0.3.0 chain: `python3 -m pytest tests -q` inside the image above with one B70 passed through gave 825 passed, 0 failed, 0 skipped in 371 s (88 of them need no GPU). New or changed GPU tests in 0.3.0: M = 1 to 8 decode against the Triton path, row-by-row M-invariance of the fused decode kernels (K = 256, 640, 22016), the wide-K oracle tests (K = 17536, 19968, 22016), both zebins admitted once, XPU-graph replay at M = 5 and 16, and an INT32 saturation test (all activations 127 or -128, all weights `q*u = -128`, `K = 131008`, exact sum).

The 0.4.0 check, no GPU: `pytest tests -q` in the image above with `--cpuset-cpus` one core and no `/dev/dri` gave 220 passed, 743 skipped (0.3.0 baseline for the same call: 140 passed, 743 skipped; the 80 new tests are the `--min-expert-tokens auto`, resume-pin and embedding-scale tests, the DFlash2 layer-offset tests and the draft-head tests). The skips are the GPU tests. Dense Llama and Qwen3.5 quantize and export byte-identically to 0.3.0 (layer files, KL scoreboard, per-token KL, exported tensors, manifest), and a `python -O` quantize, export and verify gives the same bytes.

The 0.5.0 check: `python3 -m pytest tests -q` inside the image above with one B70 passed through gave 1072 passed, 1 skipped, 0 failed in 568 s. With no `/dev/dri` and one CPU core: 234 passed, 797 skipped. Without a GPU the attention-backend tests skip, because vLLM's XPU flash-attention exists only on XPU.

`bench_moe.py` measures one routed-expert layer, and `bench_moe_grouped.py` compares the pair path, the grouped path and vLLM's BF16 experts. `e2e_vllm_moe.py` converts tiny random MoE models, runs them in a full `vllm.LLM` engine with XPU graphs and with `--enforce-eager`, and scores both against an FP32 transformers model holding the dequantized weights. It needs the package installed.

The package ships two kernel binaries with the same kernels: `hf_int4_kernels_bmg.bin` (256 GRF per thread, used for prefill, ACTQ and MoE) and `hf_int4_kernels_decode128_bmg.bin` (128 GRF, used for the fused W4A16 decode kernels at M = 1 to 8, the MoE pair and grouped Digit-DPAS kernels, and every TurboQuant attention kernel). To rebuild both, run `hf_int4_g16_xpu/native/build_kernels.sh` inside the same image; it needs no GPU. The script fails unless every kernel of the 256-GRF binary is 256 GRF and every decode kernel of the 128-GRF binary is 128 GRF with no spill. Rebuilding the 0.2.0 source in the image reproduces the shipped 0.2.0 binary byte for byte (SHA-256 `5ce45179…`).

## Measured on Qwen3.8-27B (2026-11-25)

Live `vllm serve` against the shipped `GPTQ-Int4-sym-G128` checkpoint with `HF_INT4_G16_MODE=auto`. Both arms used identical flags (`--max-model-len 36864 --max-num-seqs 96 --gpu-memory-utilization 0.90 --no-enable-prefix-caching`), one B70 at a 230 W cap, XPU graphs on, interleaved ABABAB, `n=6`, thinking off, `T=0.7`, `top_p=0.8`, `top_k=20`, 256 output tokens.

| Measurement | This plugin | GPTQ in stock vLLM |
|---|---:|---:|
| 8K prefill | 2,364 tok/s | 1,849 tok/s |
| 32K prefill | 2,054 tok/s | 1,634 tok/s |
| Decode, one request, 0K / 8K / 32K | 29.48 / 28.38 / 26.26 tok/s | 33.42 / 31.95 / 29.20 tok/s |
| Total decode, 4 requests (`n=3`) | 69.06 tok/s | 97.93 tok/s |

Prefill is faster and single-user decode is slower (about 10 to 12% vs shipped GPTQ on `Qwen3.8-27B`). On quiet-host `FP8` KV cold turns from `8K` to `128K` (`Exp 22`, 256 output tokens), faster prefill wins full-turn wall clock and energy at `32K` (`+2.25 s`, `-7.0%` J), `64K` (`+4.51 s`, `-6.7%` J), and `128K` (`+5.36 s`, `-3.0%` J) up to break-even reply lengths (`~791` to `~1,455` tokens), while warm prefix-cached multi-turn workloads still favor decode speed. The full V11 method, quality measurements, and 49 sanitized receipts are in the [quantization study V11](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/blob/master/docs/qwen38-27b/quantization-study-v11-202611/README.md) (V10 remains immutable under `docs/qwen38-27b/quantization-study-202611/`).

## Limits

- MoE prefill is still slower than vLLM's BF16 experts at large batches. One layer through vLLM's MoE runner at 512 tokens, random weights, quiet-host Gate 5 (`432` cooled samples `<= 55 C`, `230 W / 2,800 MHz`):

  | Expert shape | Pair path | Grouped (default) | vLLM BF16 |
  |---|---:|---:|---:|
  | Gemma-4-26B eager (128 experts, top 8) | 24.45 ms | 7.17 ms | 3.97 ms |
  | Gemma-4-26B graph (128 experts, top 8) | 24.19 ms | 6.88 ms | 3.73 ms |
  | Qwen3.6-35B eager (256 experts, top 8) | 15.05 ms | 4.59 ms | 3.36 ms |

  At 64 tokens the grouped runner took 1.61 ms and 1.45 ms, against 2.91 ms and 2.70 ms for BF16. At 16 tokens grouping does not help in eager mode, because there are about as many experts as routed pairs: the routed experts took 1.01 ms grouped against 1.02 ms paired (Gemma-4 shape), and 0.85 ms against 0.74 ms (Qwen shape, grouped is slower; its runner call took 0.94 ms against 0.83 ms). Under XPU graph replay at 16 tokens it was 0.70 ms against 0.83 ms, and 0.53 ms against 0.55 ms.
- Real MoE serving scope: `google/gemma-4-26B-A4B-it` (`14.64 GiB` on disk, `hf_int4_g16/2`, full multimodal `Gemma4ForConditionalGeneration`) was converted deterministically and served live in `vllm serve` with XPU graphs enabled on a verified quiet host (`Exp 21`, `host_quiet: true`, `230 W / 2,800 MHz`, `52 to 55 C`, `n=3`, model-card sampling: `84.76 tok/s` at 51 prompt tokens, `70.80 tok/s` at 1,988 tokens, `55.60 tok/s` at 8,133 tokens; `8/8` text and code canaries, live vision pass, live vs offline WikiText-2 PPL `25.983` vs `25.982`). Neither the raw-text nor the default `--cal-chat-template` Gemma sidecar is published (raw-text failed OOD chat; default `--cal-chat-template` passed WT2 `-20.3%` and OOD chat `-22.9%` but missed the served-kernel Code 95% CI upper bound by `+0.00073`). `Qwen3_5MoeForConditionalGeneration` and other MoE families have been exercised in `vllm.LLM` only on tiny random weights so far.
- NemotronH experts do not load: they are non-gated, and the MoE method supports gated activations only. Had64 removes the `K=1856` width limit, not this one.
- Had64 rotates every block of a projection at width 64. On `google/gemma-4-26B-A4B-it` (`K=704` and `K=2112`, `E=128`), uniform Had64 with chat-calibrated `shared_only` BiasCorr passed both the 3-check and 4-check OOD chat KL gates (`0.138 -> 0.097` WT2, `0.193 -> 0.138` Code, `1.167 -> 0.982` OOD), was not worse than mixed `128+64` (`Exp 17B`), and stacked additively with BiasCorr without cancelling (`Had64 -0.022`, `BiasCorr -0.058`, both `-0.070`, interaction CI `[-0.008, +0.027]`). Uniform Had64 has not yet been KL-gated on other `K % 128 == 64` MoE architectures (`Qwen3.6-35B-A3B` has every quantized `K` divisible by `128`).
- With tensor parallelism above 1, row-parallel layers use W4A16 and add `bias_corr` on rank 0 only. Live two-GPU vLLM collectives have not been benchmarked.
- The native kernels use Intel 2D block I/O, so they need the effective base address of `q_pack` aligned to 64 bytes, `N >= 16` and `N % 16 == 0`. The W4A8 DPAS path also needs `N >= 32`. They need `K % 64 == 0` and `K <= 131008` (`NATIVE_K_MAX`): W4A8 sums INT8 activations (any value in `[-128, 127]`, because a caller-owned INT8 tensor may hold `-128`) times INT8 weights `q*u` (at most 128 in magnitude) in INT32, which allows `K` up to 131,071, and 131,008 is the largest multiple of 64 below that (`131008 * 128 * 128 = 2,146,435,072`). Digit-DPAS W4A16 (dense batches above 8 rows, grouped MoE) also sums INT8 products in INT32 and has the same bound. The fused W4A16 decode, Triton W4A16 and the SIMT MoE kernels accumulate in FP32; native dense W4A16 still refuses `K > 131008`, and MoE falls back to SIMT above it. Under `auto`, other shapes and views run on Triton and log a warning once per layer shape and cause; `native` raises with the cause. W4A8 rejects `K > 131008`. The kernels' shared-memory buffers do not depend on `K` (source reading); widths above 17408 have run on the XPU only through the tests listed under Test (825 passed, 0 skipped, on one B70 for 0.3.0).
- One known layer falls off the native path under this rule: the Mamba `in_proj` of the tiny GraniteMoeHybrid smoke model is `[1064, 256]` (`1064 % 16 == 8`), so its single-token decode runs on Triton. 0.1.0's `N % 8` rule would have kept it native. Hybrid models whose `in_proj` width follows the same formula are likely affected too (not checked on a real checkpoint). Every dense layer of the Qwen3.8-27B `/1` checkpoint has `N % 16 == 0`.
- The on-disk layout `xe2_dpas_native_v1` is specific to this plugin. It is not a GPTQ or AWQ interchange format.
