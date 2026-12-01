# HF-INT4-G16: Silicon-First 4-Bit Quantization, Full-Hessian GPTQ, and Out-of-Tree vLLM Serving on Intel Arc Pro B70 (Xe2)

![HF-INT4-G16 Open Research Summary](figures/hf-int4-g16-research-launch.png)

> **Release & Evidence Pin:** Plugin [`vllm-hf-int4-g16-xpu@v0.4.1`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/releases/tag/v0.4.1) (`f24153d`, full GPU suite `970 passed, 1 skipped, 0 failed`) · Sanitized receipts in [`intel-arc-pro-b70-inference-cookbook@v1.27.0`](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/releases/tag/v1.27.0) · Live checkpoints on [`huggingface.co/SergiioB`](https://huggingface.co/SergiioB).  
> **Scope rule:** Every quantitative claim below is tied to a committed JSON receipt, verifier log, or test run. Lower KL is better everywhere (mean nats per scored token against BF16 on causal held-out windows). All live serving measurements were collected on **one Intel Arc Pro B70 (32 GB GDDR6, 230 W)** on stock `vllm/vllm-openai-xpu:v0.31.0` with no engine fork.

---

## 1. Executive Summary & Honest Scoreboard

This research program started with a concrete systems question: **can 27B–33B dense models and 26B-class MoE models run with high 4-bit fidelity on a single 32 GB Intel Arc Pro B70 inside stock vLLM, without forking the engine?**

Rather than porting CUDA-centric coarse formats (`GPTQ-G128`, `AWQ`, `FP4/FP8` emulation), we designed **`HF-INT4-G16`** from Xe2 hardware constraints up and measured both what works and what fails across 12 model families, ultra-low-bit regimes, KV compression, trellis coding, and live single-card serving:

1. **12/12 model families beat MLX-4bit (asymmetric G64) in data-free causal KL** — and **11/11** families with a SymINT4-G128 RTN arm beat it too. On `Qwen3.8-27B`, data-free `HF-INT4-G16` also beats the shipped calibrated `GPTQ-G128` checkpoint.
2. **Closed-loop Full-Hessian GPTQ v2 (`v0.4.1`) cuts KL drift 50%–70% further vs RTN** across three distinct architectures — two dense families (`Qwen3.8-27B`, `Nanbeige4.3-33B`) and one 128-expert MoE (`Gemma-4-26B-A4B-it`) — all published on Hugging Face and bit-verified by SHA-256 down to every tensor payload.
3. **Served perplexity matches offline quantization simulation within `<1.0%`** on both Nanbeige (`0.58%` WT2 / `0.26%` Code) and Gemma-4 MoE (`0.74%` WT2 / `0.76%` Code across two fresh boots).
4. **Live single-card serving on stock vLLM XPU (`pip install --no-deps`, zero engine fork, `0` plugin Triton fallbacks):**
   - **`Qwen3.8-27B` (Dense):** `22/26` quality battery (vs `21/26` EXL3), `30.86 → 22.15 tok/s` serial decode (`0 → 128K`).
   - **`Nanbeige4.3-33B` (Dense, 2nd family):** `−62.6%` WT2 / `−61.7%` Code KL (W4A16; `−49.6% / −55.0%` W4A8), `27.63 → 23.19 tok/s` reasoning decode (`0 → 32K`).
   - **`Gemma-4-26B-A4B-it` (128-expert MoE):** `−68.0%` WT2 / `−69.9%` Code / `−66.7%` OOD-chat KL (`V2_GPTQ_AUTO`), **`20/26` vs `17/26` plain RTN (`3 fixed, 0 broken`)**, and **`86.04 / 58.24 / 40.49 tok/s`** decode at `0 / 8K / 32K` (`--kv-cache-dtype auto`).
5. **Published negative results & failure boundaries (equally durable):**
   - **BiasCorr rescues 2-bit (`31/160 → 93/160`, exact paired McNemar `p = 1.02e-12`),** surviving untruncated GSM8K controls (`6/17 → 15/17`, `p = 0.0039`). **At 3-bit, the apparent GSM8K rescue was a 384-token truncation artifact:** at a 1,024-token cap, uncorrected 3-bit scores `58/60` vs `57/60` with BiasCorr (`0 fixed, 1 broken, p = 1.0`).
   - **Raw text breaks instruction-tuned Gemma-4 calibration:** even with `<bos>`, raw prose/code puts `google/gemma-4-26B-A4B-it` off-distribution (`BF16 WT2 PPL = 29,406.8`). Wrapping rows with `--chat-template` (`eval_start_pos = 19`) restores in-distribution scoring (`WT2 PPL = 25.49`, `Code = 12.17`) and closes the served-vs-offline parity gate.
   - **FP8 KV cache cuts Gemma-4 8K decode speed by `2.4×` on vLLM XPU** (`24.21` vs `58.18 tok/s`; `3.7×` at 32K). Always serve Gemma-4 with `--kv-cache-dtype auto`.
   - **Plain rotated scalar KV beats 1-bit QJL TurboQuant by `2.65×–3.13×` lower KL at 3–4 bit budgets** (`K3V4`: `0.0169` vs `0.0529`).
   - **Trellis coding (`TFQ3`) still wins pure rate-distortion** on matched matrices, while scalar `HF-INT4-G16` wins zero-fork serving simplicity and avoids endpoint `lm_head` substitution tax.

---

## 2. Silicon-First Format Design (Intel Xe2 BMG-G31)

The Intel Arc Pro B70 (`bmg_g31`, Xe2) imposes hard physical constraints:

- **32 GB GDDR6**, ~608 GB/s pin bandwidth (~540.8 GB/s measured large-tile stream).
- **32 Xe-cores / 256 XMX units.**
- **No native FP4 or FP8 DPAS matrix path:** BF16/FP16 use DPAS `K16`, while INT8 uses `K32` at roughly `2×` peak matrix throughput.

Single-stream LLM decode is memory-bandwidth bound, while prefill is compute/XMX bound. Emulating FP4 or reading scattered bitstreams wastes bandwidth and register file before math starts. **`HF-INT4-G16` (`Had128NoPerm` / `Had64`)** matches Xe2 directly:

1. **Online Block Hadamard Rotation (`Had128` when `K % 128 == 0`, else `Had64`):** distributes isolated activation/weight outliers uniformly across the block with zero random permutation overhead (`NoPerm`).
2. **Group-16 Micro-Scales (`HF-INT4-G16`):** packs **8× INT4 weights per `int32` (`q_pack`)** with compact hierarchical group-16 scales (`u_pack` + FP32 `d_row` super-scales), landing at ~4.26 bpw while keeping sequential coalesced loads for Xe2 subgroups.
3. **Hybrid Native Dispatch (`HF_INT4_G16_MODE=auto`):**
   - Dense prefill runs **W4A8** (Xe2 INT8 DPAS `K32`) and decode runs **W4A16** (fused Level Zero / ESIMD 128-GRF decode kernels).
   - MoE routed experts (`hf_int4_g16/2`) run device-side expert bucketing + native **W4A16** grouped kernels, reading routing strictly on-device so XPU graph replay stays exact.
4. **Strict Fail-Closed Format Versioning:** `hf_int4_g16/1` (dense Had128) and `hf_int4_g16/2` (Had64 + routed experts) reject unknown tensor types, bad sidecar keys, mismatched shapes, missing BOS, and MoE `TP > 1` before the first forward pass.

> *Note on Hugging Face Hub parameter badges:* Because `q_pack` packs 8× INT4 weights into each `int32`, Hub's automatic safetensors element counter displays ~7B physical elements on 27B–33B `HF-INT4-G16` repos. All logical parameters are present and verified by `tensor_sha256_manifest.json`.

---

## 3. Data-Free 12-Family Sweep

Across 12 distinct open model families (dense, GQA, hybrid-attention, and MoE), data-free `Had128NoPerm + HF-INT4-G16` consistently achieves lower causal KL against BF16 than both asymmetric `MLX-4bit (G64)` (`12/12`) and `SymINT4-G128 RTN` (`11/11` where measured):

![12-Family Data-Free Sweep](figures/chart1_12family_hfg16_sweep.png)

Per-projection sensitivity analysis across the 12 families also confirms that value projections (`v_proj`) and down projections carry systematically higher quantization sensitivity than key projections (`k_proj`), motivating per-group Hessian damping (`attn_in/out: 0.05`, `mlp_in: 0.10`, `mlp_down: 0.35`) in our v2 GPTQ solver:

![V vs K Projection Sensitivity Across 12 Families](figures/chart6_vk_sensitivity_12families.png)

---

## 4. Closed-Loop Full-Hessian GPTQ v2 (`v0.4.1`) Across 3 Live Models

Data-free rounding leaves 50%–70% of remaining KL drift on the table. `quantize_gptq.py` implements sequential closed-loop Full-Hessian uncentered GPTQ (`full_h_uncentered_gptq_v1`) over both dense linears and MoE routed experts, with automatic cold-expert thresholding (`--min-expert-tokens auto = max(64, hidden_size)`), stability guards (`0` fallback triggers on Gemma-4), and full resume pins (`code_sha256` + corpus digests).

### Live Serving Summary (1× Intel Arc Pro B70, 32 GB, 230 W, stock vLLM XPU)

| Model | Arch | HF Checkpoint (SHA-256 Verified) | KL Reduction vs RTN | Served vs Offline PPL (`tol 1%`) | 26-Item Greedy Battery | Decode Speed (`tok/s`, n=3 med) |
|---|---|---|---|---|---|---|
| **Qwen3.8-27B** | Dense 27B | [`Qwen3.8-27B-HF-INT4-G16-GPTQ`](https://huggingface.co/SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ) (`2,191` tensors) | Beats shipped GPTQ-G128 | Verified | **`22/26`** *(EXL3: `21/26`)* | `30.86 → 22.15` (`0 → 128K`, fp8 KV) |
| **Nanbeige4.3-33B** | Dense 33B | [`Nanbeige4.3-33B-HF-INT4-G16-GPTQ`](https://huggingface.co/SergiioB/Nanbeige4.3-33B-HF-INT4-G16-GPTQ) (`1,199` tensors) | **−62.6%** WT2 / **−61.7%** Code (W4A16) · **−49.6% / −55.0%** (W4A8) | **PASS** (`0.58%` WT2, `0.26%` Code) | `20/26` *(no same-session BF16 ref)* | `27.63 → 23.19` (`0 → 32K`, reasoning, fp8 KV) |
| **Gemma-4-26B-A4B-it** | 128-Expert MoE (4B active) | [`gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ`](https://huggingface.co/SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ) (`35,923` tensors) | **−68.0%** WT2 / **−69.9%** Code / **−66.7%** OOD Chat (`V2_GPTQ_AUTO`) | **PASS** (`0.74%` WT2, `0.76%` Code, 2 boots identical) | **`20/26` vs `17/26` RTN** (**`3` fixed, `0` broken**) | **`86.04 / 58.24 / 40.49`** (`0 / 8K / 32K`, `auto` KV) |

### Deep-Dive: Solving Gemma-4 MoE Parity & Speed (`v0.4.1`)

Our first Gemma-4 MoE run (`2026-11-30`) hit two severe blockers that we root-caused and closed in `v0.4.1`:

1. **Calibration & Parity Failure (`PPL 29,406 → 25.5`):** Raw prose/code rows — even prefixed with `<bos>` — put instruction-tuned `google/gemma-4-26B-A4B-it` severely off-distribution (`BF16 WT2 PPL = 29,406.8`), and offline `V2_GPTQ_W4A8` quantized routed experts to W4A8 whereas live serving runs dense `W4A8` + experts `W4A16`. Adding `--chat-template` (`eval_start_pos = 19`) and the `V2_GPTQ_AUTO` scoring arm brought BF16 WT2 PPL to `25.49` (Code `12.17`), passed served-vs-offline parity across two fresh boots (`GPTQ_1` and `GPTQ_2` both `WT2 24.7174` / `Code 12.2540`), and improved the 26-item paired battery from `17/26` (same-session `RTN_ctrl`) to **`20/26`** (`3 fixed`: `exact.string.transform`, `tool.email.arrays_and_body`, `tool.refusal.no_applicable_tool`; `0 broken`; `GPTQ_1 == GPTQ_2` bit-exact).
2. **FP8 KV Regression (`2.41×` at 8K, `3.71×` at 32K):** Switching only `--kv-cache-dtype fp8 → auto` lifted decode from `78.49 / 24.18 / 10.90` to **`86.04 / 58.24 / 40.49 tok/s`** and cut 32K request energy from `202.2` to `112.45 J/token` (`−44%`), while interleaved `GPTQ_1 → RTN_ctrl → GPTQ_2` confirmed zero throughput penalty vs RTN (`85.83 / 58.23 / 40.62 tok/s`).

Full sanitized receipts: [Cookbook `results/gemma4-26b-a4b/hf-int4-g16-v2-20261201/SUMMARY.md`](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/blob/master/results/gemma4-26b-a4b/hf-int4-g16-v2-20261201/SUMMARY.md) and [`results/nanbeige43-33b/hf-int4-g16-v2-20261130/`](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/tree/master/results/nanbeige43-33b/hf-int4-g16-v2-20261130).

---

## 5. BiasCorr, Ultra-Low-Bit Rescue, and Where Methods Break

A major contribution of the broader study is mapping **where first-order activation bias correction (`BiasCorr`) helps and where it fails**:

![BiasCorr Gate Landscape Across 12 Architectures](figures/chart2_biascorr_gate_landscape.png)

- **At 4-bit:** `BiasCorr` is architecture-dependent — helpful on uncalibrated RTN models with persistent mean error, neutral or harmful on small dense models and already-calibrated GPTQ checkpoints. An automatic out-of-domain gate is mandatory.
- **At 2-bit (`had_int2_g16`, ~2.26 bpw), rescue is dramatic and statistically unmistakable:** adding a single `14.89 MiB` FP32 BiasCorr sidecar lifted a controlled 160-item battery from **`31/160 → 93/160`** (`72 fixed, 10 broken`, exact paired McNemar `p = 1.02e-12`; GSM8K `8/60 → 50/60`, `p = 4.55e-13`; surviving untruncated controls `6/17 → 15/17`, `p = 0.0039`).
- **At 3-bit, the apparent GSM8K win was a truncation artifact (critical null result):** both 3-bit arms scored `122/160` total, and raising the GSM8K generation cap from `384 → 1,024` tokens eliminated the apparent `41 → 48` gain: uncorrected 3-bit scored **`58/60`** (zero cut-offs) vs **`57/60`** with BiasCorr (`0 fixed, 1 broken, p = 1.0`).
- **Trained ternary vs PTQ:** PrismML `Ternary-Bonsai-2-27B` (combined 3-domain KL `0.653`) substantially beats PTQ ternary G64+BC (`2.689`) and PTQ INT2-G16+BC (`1.138`), yet still trails PTQ INT3-G16+BC (`0.271`), and every tested BiasCorr variant degrades Bonsai.

![Ultra-Low-Bit PPL Curve and 2-Bit Task Rescue](figures/chart3_ultralowbit_2bit_rescue.png)

---

## 6. KV Cache Compression & Trellis vs Scalar Limits

- **Rotated scalar KV beats 1-bit QJL TurboQuant at 3–4 bit budgets:** Stacking sign-flip + Hadamard-256 + Lloyd-Max scalar KV quantization (`Polar`) on top of `HF-INT4-G16` beats the tested TurboQuant-style `(b-1)-bit + 1-bit QJL` residual sketch by **`3.13×` lower KL at `K3V4`** (`0.0169` vs `0.0529`) and **`2.65×` at `K3V3`** (`0.0242` vs `0.0640`). Sacrificing one scalar bit for an unbiased but high-variance (`~1.57×` MSE) random projection loses at 3–4 bit total budgets.

![Rotated KV vs TurboQuant QJL](figures/chart4_kv_rotated_vs_turboquant.png)

- **Trellis (`TFQ3`) vs scalar `HF-INT4-G16`:** On 400 matched Qwen3.8-27B decoder matrices, 4.00 bpw `TFQ3` beats 4.26 bpw scalar `HF-INT4-G16` in raw rate-distortion (`0.0253` vs `0.0318` WT2 KL), while shipped `TFQ3` artifacts incur a nonzero `lm_head`/embedding substitution tax that `HF-INT4-G16` avoids by leaving endpoints in BF16.

---

## 7. Quick Reproduction (Zero Engine Fork)

On stock `vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7` (1× Intel Arc Pro B70):

```bash
# 1. Install out-of-tree plugin (registers vllm.general_plugins automatically)
pip install --no-deps git+https://github.com/SergiioB/vllm-hf-int4-g16-xpu@v0.4.1

# 2. Serve Gemma-4-26B-A4B-it MoE (always use --kv-cache-dtype auto on Gemma-4)
HF_INT4_G16_BACKEND=native HF_INT4_G16_MODE=auto vllm serve \
  SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ \
  --max-model-len 32768 --max-num-seqs 8 --gpu-memory-utilization 0.90 \
  --kv-cache-dtype auto --trust-remote-code \
  --enable-auto-tool-choice --tool-call-parser gemma4
```

Verify downloaded bytes against the signed per-tensor SHA-256 manifest:

```bash
python3 tools/eval-diff/verify_public_hf_checkpoint.py \
  --manifest tensor_sha256_manifest.json --checkpoint-dir /path/to/download
```

---

## 8. Explicit Boundaries & Call for Multi-Card Community Testing

- **Hardware tested:** Only Intel Arc Pro B70 (32 GB, 230 W). No B60 or other-GPU claims are made.
- **MoE tensor parallelism:** Single-GPU (`--tensor-parallel-size 1`) only; the plugin fails closed on MoE `TP > 1`.
- **Dense multi-card `TP=2/4/8`:** Unverified on `v0.4.1` (`HF_INT4_G16_BACKEND=native` W4A16 coverage ends at `M=8`, so vLLM TP=2 profiling at `M=2048` fails without fallback). Community testers with **4× or 8× B70** systems are invited to collaborate via GitHub Discussions/Issues.
- **Speculative decoding:** Stock MTP2 on Qwen3.8-27B is lossy at `>=8K` (`1/4` greedy exact), INT4 DFlash2 is lossy (`0/2`), and `build_draft_head.py` ships the opt-in reduced-vocab INT4 draft-head builder/verifier only (no vLLM engine hook).
