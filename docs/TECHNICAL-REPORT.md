# HF-INT4-G16: Silicon-First 4-Bit Quantization, BiasCorr Boundaries, Full-Hessian GPTQ, and Stock vLLM Serving on Intel Arc Pro B70 (Xe2)

![HF-INT4-G16 Open Research Overview](figures/hf-int4-g16-research-launch.png)

> **Pinned Artifacts:** Plugin [`vllm-hf-int4-g16-xpu@v0.4.1`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/releases/tag/v0.4.1) (`f24153d`, GPU pytest `970 passed, 1 skipped, 0 failed`). Sanitized receipts in [`intel-arc-pro-b70-inference-cookbook@v1.27.0`](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/releases/tag/v1.27.0). Live checkpoints in the [Hugging Face collection](https://huggingface.co/collections/SergiioB/hf-int4-g16-xe2-4-bit-gptq-intel-arc-b70-6b0f2e18487ffa3d2e4388c1).
>
> **Evidence Rule:** Every number in this report comes from a committed JSON receipt, verifier log, or GPU test run. Lower KL is better everywhere (mean nats per scored token against BF16 on causal held-out windows). All live serving runs were collected on one Intel Arc Pro B70 (32 GB GDDR6, 230 W) using stock `vllm/vllm-openai-xpu:v0.31.0` with no engine fork.

## 1. Executive Summary and Scoreboard

This project began with a narrow question: can a 27B to 33B dense model or a 26B-class MoE run with strong 4-bit fidelity on one 32 GB Intel Arc Pro B70 inside stock vLLM, without forking the serving engine? It grew into a full measurement program covering hardware-aligned 4-bit weight formats, activation bias correction, ultra-low-bit rescue, KV cache compression, trellis coding, grouped MoE kernels, and closed-loop Full-Hessian GPTQ.

The durable findings are:

1. **Silicon-first 4-bit format (`Had128NoPerm` / `Had64` + `HF-INT4-G16`):** In data-free causal KL sweeps, `HF-INT4-G16` beats `MLX-4bit` (asymmetric group-64) across 12 of 12 tested model families and beats `SymINT4-G128` RTN across 11 of 11 families that have that arm. On `Qwen3.8-27B`, data-free `HF-INT4-G16` also beats the shipped calibrated `GPTQ-G128` checkpoint.
2. **Closed-loop Full-Hessian GPTQ v2 (`v0.4.1`):** Adding sequential Full-H GPTQ cuts KL drift by another 50% to 70% versus plain RTN across two dense families (`Qwen3.8-27B`, `Nanbeige4.3-33B`) and a 128-expert MoE (`Gemma-4-26B-A4B-it`). All three checkpoints are public on Hugging Face and bit-verified down to every tensor payload by SHA-256.
3. **Served parity and live speed on one B70 (no engine fork):** Served perplexity in `HF_INT4_G16_MODE=auto` matches offline quantization simulation within 1.0% on both `Nanbeige4.3-33B` (`0.58%` WT2, `0.26%` Code) and `Gemma-4-26B-A4B-it` (`0.74%` WT2, `0.76%` Code, identical across two fresh container boots). `Gemma-4-26B-A4B-it` runs at `86.04 / 58.24 / 40.49 tok/s` across `0 / 8K / 32K` context with `--kv-cache-dtype auto` and improves the 26-item paired greedy battery from `17/26` (plain RTN) to `20/26` (`3 fixed, 0 broken`).
4. **BiasCorr works sharply at 2-bit and is architecture-dependent at 4-bit:** At 2-bit (`had_int2_g16`, 2.26 bpw), a single 14.89 MiB FP32 BiasCorr sidecar raises a controlled 160-item battery from `31/160` to `93/160` (exact paired McNemar `p = 1.02e-12`), surviving untruncated GSM8K controls (`6/17` to `15/17`, `p = 0.0039`). At 4-bit, BiasCorr helps architectures with a stable mean error shift (`Qwen3.8`, `Granite-4.0-H-Tiny`, `Gemma-4`) and hurts small dense models (`SmolLM2`, `Llama-3.2-3B`, `Phi-4-mini`, `OLMo-2-7B`) plus already-calibrated GPTQ and Bonsai checkpoints.
5. **Published negative results define the real boundaries:**
   - At 3-bit, an early GSM8K gain (`41` to `48` at a 384-token cap) turned out to be a truncation artifact. Raising the cap to 1,024 tokens eliminated the gain (`58/60` uncorrected vs `57/60` with BiasCorr, `p = 1.0`).
   - Plain rotated scalar KV compression beats the tested 1-bit QJL TurboQuant residual sketch by `2.65x` to `3.13x` lower KL at 3 to 4 bit budgets.
   - Trellis coding (`TFQ3`) beats scalar `HF-INT4-G16` in pure rate-distortion on matched matrices, while shipped `TFQ3` artifacts carry an endpoint `lm_head` substitution tax that `HF-INT4-G16` avoids.
   - Raw prose/code text puts instruction-tuned `Gemma-4-26B-A4B-it` off-distribution even with `<bos>` (`BF16 WT2 PPL = 29,406.8`). Wrapping rows with `--chat-template` (`eval_start_pos = 19`) restores normal scoring (`25.49` WT2, `12.17` Code).
   - Serving `Gemma-4-26B-A4B-it` with `--kv-cache-dtype fp8` cuts 8K decode speed by `2.41x` (`24.18` vs `58.24 tok/s`) and 32K speed by `3.71x` (`10.90` vs `40.49 tok/s`). Always use `--kv-cache-dtype auto` on Gemma-4.

## 2. Silicon-First Format Discovery (Intel Xe2 BMG-G31)

### 2.1 Hardware Constraints

The target card is the Intel Arc Pro B70 (`bmg_g31`, Xe2 architecture):

- 32 GB GDDR6 per card.
- About 608 GB/s pin bandwidth, with about 540.8 GB/s measured on large contiguous streams.
- 32 Xe-cores and 256 XMX matrix units.
- No native FP4 or FP8 DPAS matrix instruction on Xe2.
- BF16 and FP16 matrix math run on DPAS `K16`.
- INT8 matrix math runs on DPAS `K32` at roughly 2x peak throughput.

Single-stream decode is memory-bandwidth bound, while long prefill is compute bound. A format that stores FP4 or scattered irregular bitstreams forces extra unpack and emulation work before arithmetic starts.

### 2.2 Why Had128NoPerm / Had64 Plus Group-16 Micro-Scales

`HF-INT4-G16` packs 8 signed INT4 weights into each `int32` (`q_pack`) in groups of 16, paired with compact hierarchical scales (`u_pack` and FP32 `d_row` super-scales), landing at about 4.26 bpw. Before scalar rounding, an online block Hadamard transform spreads isolated magnitude outliers across a 128-wide block (`Had128` when `K % 128 == 0`, otherwise `Had64` when `K % 64 == 0`).

`NoPerm` means the serving layout requires no random channel permutation table. Loads stay coalesced for Xe2 16-wide sub-groups and 2D block-I/O surfaces. Dense prefill uses `W4A8` (Xe2 INT8 DPAS `K32`), dense decode uses fused 128-GRF `W4A16` Level Zero kernels, and MoE routed experts use native device-bucketed `W4A16` kernels so XPU graph replay stays exact.

*Note on Hugging Face Hub parameter badges:* Hub counts physical elements stored in `.safetensors`. Because `q_pack` packs 8 INT4 weights per `int32`, Hub shows ~5B to 7B elements on 26B to 33B `HF-INT4-G16` repositories. All logical model weights are present and verified by `tensor_sha256_manifest.json`.

### 2.3 The 12-Family Data-Free Sweep

Every model family below was evaluated in causal mode against its BF16 reference. `HF-INT4-G16` achieves lower combined KL than `MLX-4bit` (asymmetric group-64) in 12 of 12 families, and lower KL than `SymINT4-G128` RTN in all 11 families that include that arm. (Because receipts span several experiment waves, compare within each row rather than summing across different corpus subsets.)

| Family | HF-G16 Combined KL | MLX-G64 Combined KL | Receipt Scope |
|---|---:|---:|---|
| Qwen3.8-27B | 0.0904 | 0.1173 | WT2 + code mean, Exp13A |
| Qwen2.5-1.5B | 0.1273 | 0.1787 | WT2 + code mean, Exp13B |
| SmolLM2-1.7B | 0.1662 | 0.1910 | WT2 + code mean, Exp13B |
| Llama-3.2-3B | 0.0796 | 0.1028 | compact combined KL, Exp15B |
| OLMo-2-7B | 0.0689 | 0.0905 | compact combined KL, Exp15B |
| OLMoE-1B7B | 0.1064 | 0.1344 | compact combined KL, Exp15B |
| Phi-4-mini | 0.1917 | 0.2298 | compact combined KL, Exp15B |
| Granite-4.0-H-Tiny | 0.1025 | 0.1320 | combined causal KL, Exp17A |
| Gemma-4-E4B-it | 0.2831 | 0.5052 | combined causal KL, Exp17A |
| Qwen3-8B | 0.1133 | 0.1468 | combined causal KL, Exp17A |
| Gemma-4-26B-A4B-it | 0.1577 | 0.2621 | chat-layout causal KL, Exp17B |
| Qwen3.6-35B-A3B | 0.1111 | 0.1559 | WT2 + code mean, Exp17C |

![12-Family Data-Free Sweep](figures/chart1_12family_hfg16_sweep.png)

Across the same 12 families, value projections (`v_proj`) and MLP down projections show consistently higher quantization sensitivity than key projections (`k_proj`). That finding directly sets our v2 GPTQ per-group Hessian damping schedule (`attn_in/out: 0.05`, `mlp_in: 0.10`, `mlp_down: 0.35`).

![V vs K Projection Sensitivity Across 12 Families](figures/chart6_vk_sensitivity_12families.png)

## 3. BiasCorr Across 12 Architectures

BiasCorr adds a small FP32 per-channel output bias vector that cancels the mean first-order quantization residual observed on a calibration pass. Our measurements falsified both extreme claims ("BiasCorr always helps" and "BiasCorr only works on Qwen").

![BiasCorr Gate Landscape Across 12 Architectures](figures/chart2_biascorr_gate_landscape.png)

### 3.1 Mandatory 4-Check Gate

No BiasCorr sidecar is allowed to ship unless it passes all four checks:

1. Improvement on positive evaluation domains (WikiText-2 and Code).
2. Negative `-b` sign-flip control does not reproduce the gain.
3. Paired 32-token block-bootstrap 95% confidence intervals exclude zero.
4. Out-of-domain chat evaluation improves with CI excluding zero, plus exact zero-bias control identity.

### 3.2 Where BiasCorr Hurts vs Helps at 4-Bit

On small dense models, plain 4-bit BiasCorr consistently degraded KL:

- `SmolLM2-1.7B`: 18% to 51% worse depending on format and domain.
- `Llama-3.2-3B`: 17% to 43% worse.
- `Phi-4-mini`: 3% to 24% worse.
- `OLMo-2-7B`: 92% to 211% worse in the worst cells.

On larger architectures with persistent mean error (`Qwen3.8`, `Granite-4.0-H-Tiny`, `Gemma-4-E4B-it`, `Gemma-4-26B-A4B-it`), BiasCorr reduced data-free KL strongly across formats:

| Gemma-4-E4B-it Arm | Data-Free KL | With BiasCorr | Reduction |
|---|---:|---:|---|
| HF-INT4-G16 W4A16 | 0.2831 | 0.2230 | ~21% lower |
| NVFP4 | 0.2557 | 0.1965 | ~23% lower |
| MLX-asym-G64 | 0.5052 | 0.3036 | ~40% lower |
| SymINT4-G128 | 1.2358 | 0.4931 | ~60% lower |

| Gemma-4-26B-A4B-it Arm | Data-Free KL | BiasCorr (All Experts) | Reduction |
|---|---:|---:|---|
| HF-INT4-G16 W4A16 | 0.1577 | 0.1126 | ~29% lower |
| NVFP4 | 0.1688 | 0.1154 | ~32% lower |
| MLX-asym-G64 | 0.2621 | 0.1692 | ~35% lower |
| SymINT4-G128 | 0.4491 | 0.2898 | ~35% lower |

### 3.3 The Shared-Only MoE Law and Calibration Distribution (`Exp17D`)

On `Gemma-4-26B-A4B-it`, applying BiasCorr only to the shared dense layers (about 2 to 2.5 MiB of sidecar tensors) matched all-expert BiasCorr while avoiding cold-expert overfitting. Equally important, raw-text calibration failed the OOD chat gate even when WikiText-2 and Code passed; chat-wrapped calibration was required to pass all four checks:

| Layout and BiasCorr (`Exp17D`) | 3-Check | 4-Check | OOD Chat KL (Base to Corrected) | 95% Block CI |
|---|---|---|---|---|
| Uniform Had64, raw-text calibration | pass | fail | 1.167 to 1.211 | [-0.074, +0.165] |
| Uniform Had64 live kernels, raw-text | pass | fail | 1.215 to 1.249 | [-0.089, +0.162] |
| Uniform Had64, chat cal, shared-only | pass | pass | 1.167 to 0.982 | [-0.263, -0.111] |
| Uniform Had64, chat cal, all-experts | pass | pass | 1.167 to 0.988 | [-0.257, -0.108] |
| Uniform Had64 live kernels, chat cal, shared-only | pass | pass | 1.215 to 1.013 | [-0.304, -0.108] |

Already-calibrated GPTQ checkpoints and trained ternary checkpoints reject BiasCorr and should ship without sidecars.

## 4. Ultra-Low-Bit Task Rescue and the 3-Bit Null Result

At 2-bit (`had_int2_g16`, ~2.26 bpw), scalar grids are coarse enough that systematic mean shifts dominate. On a frozen 160-item battery (60 GSM8K, 60 MMLU, 40 HumanEval, greedy, thinking off), one 14.89 MiB FP32 BiasCorr sidecar produced a large, statistically unambiguous rescue:

| 2-Bit Suite (`had_int2_g16`) | Data-Free | With BiasCorr | Net Change | Exact Two-Sided p |
|---|---:|---:|---:|---:|
| Total (160 items) | 31/160 | 93/160 | +62 (72 fixed, 10 broken) | `1.02e-12` |
| GSM8K | 8/60 | 50/60 | +42 (42 fixed, 0 broken) | `4.55e-13` |
| MMLU generation | 14/60 | 31/60 | +17 | `0.0033` |
| HumanEval | 9/40 | 12/40 | +3 | `0.508` (ns) |
| MMLU letter/logprob | 11/60 | 31/60 | +20 | significant |

Because the initial cap was 384 tokens, we verified the GSM8K rescue on the 17 items that finished cleanly in both 2-bit arms without truncation: uncorrected scored `6/17` versus `15/17` with BiasCorr (`p = 0.0039`).

At 3-bit, however, the exact opposite happened. Both 3-bit arms scored `122/160` overall, and `Exp20` proved that an apparent GSM8K jump from `41` to `48` at the 384-token cap was purely a generation-length truncation artifact. Raising the cap to 1,024 tokens gave `58/60` uncorrected (zero cut-offs) versus `57/60` with BiasCorr (`0 fixed, 1 broken, p = 1.0`).

![Ultra-Low-Bit PPL Curve and 2-Bit Task Rescue](figures/chart3_ultralowbit_2bit_rescue.png)

## 5. Trained Ternary (PrismML Bonsai-2-27B) vs PTQ Ternary, INT2, and INT3

Comparing shipped `PrismML Ternary-Bonsai-2-27B` against post-training quantization on the same 64-layer, 3-domain causal corpus (2,044 scored targets per domain) separates format limits from training-time optimization:

| Arm | WT2 KL | Code KL | OOD Chat KL | Combined 3-Domain KL | WT2 PPL |
|---|---:|---:|---:|---:|---:|
| Exp18 INT3-G16 + BiasCorr | lower | lower | lower | 0.2707 | best |
| **Bonsai-2-27B (as shipped)** | **0.4134** | **0.9330** | **0.6128** | **0.6531** | **11.x** |
| Exp18 INT2-G16 + BiasCorr | 0.9277 | 1.3363 | 1.1493 | 1.1378 | 20.30 |
| Exp18 Ternary-G64 + BiasCorr | 2.6113 | 2.7632 | 2.6933 | 2.6893 | 105.68 |

Across 400 ternary matrices, Bonsai trits match MSE-optimal PTQ trits on `85.34%` of entries (`32.76%` zeros vs `45.72%` for PTQ) and actually have lower weight-domain SQNR (`6.49 dB` vs `7.28 dB`) while delivering far lower output KL. Every tested BiasCorr variant made Bonsai much worse (`0.653` rose to `1.507` with weight-difference BC and up to `9.317` with activation-residual BC).

## 6. KV Cache Compression Stacked on HF-INT4-G16

In `Exp19A`, we compared plain rotated scalar KV quantization (sign flips, Hadamard-256 rotation, FP16 RMS scale, Gaussian Lloyd-Max scalar quantizer, labeled `Polar`) against a TurboQuant-style `(b-1)`-bit scalar + 1-bit QJL residual sketch (which passed its inner-product self-test with slope `0.9998` and relative MSE `1.566` vs theoretical `1.567`):

| KV Arm | Combined 3-Domain KL | Ratio vs Rotated Scalar |
|---|---:|---:|
| BF16 KV | 0.00000 | reference |
| FP8 KV | 0.00165 | baseline |
| Polar K4V4 | 0.00723 | 1.00x |
| **Polar K3V4** | **0.01689** | **1.00x** |
| TurboQuant K3V4 | 0.05289 | 3.13x worse |
| **Polar K3V3** | **0.02418** | **1.00x** |
| TurboQuant K3V3 | 0.06397 | 2.65x worse |
| Polar K2V4 | 0.05222 | 1.00x |
| TurboQuant K2V4 | 0.11863 | 2.27x worse |

At 3 to 4 bit total budgets, giving up one full scalar bit to pay for a 1-bit random-projection sketch adds more variance than the unbiasedness saves.

![Rotated KV vs TurboQuant QJL](figures/chart4_kv_rotated_vs_turboquant.png)

## 7. Trellis Coding (TFQ3) vs Scalar HF-INT4-G16 Limits

`Exp15A` compared 4.00 bpw trellis-coded `TFQ3-4b` with 4.26 bpw scalar `HF-INT4-G16` on 400 matched decoder matrices of `Qwen3.8-27B`:

| Arm | WT2 KL | Code KL |
|---|---:|---:|
| TFQ3 matched400 | 0.0253 | 0.1104 |
| TFQ3 matched400 + BC | 0.0185 | 0.0888 |
| HF-G16 matched400 W4A16 DF | 0.0318 | 0.1480 |
| HF-G16 matched400 W4A16 BC | 0.0272 | 0.1278 |
| TFQ3 as shipped | 0.0321 | 0.1133 |
| HF-G16 as shipped W4A16 BC | 0.0271 | 0.1290 |

Trellis coding clearly wins pure rate-distortion on matched matrices. However, shipped `TFQ3` modifies endpoint tensors (`lm_head` and embeddings): running a BF16 body with only the `TFQ3 lm_head` introduces `0.0068` WT2 KL and `0.0033` Code KL (up to `4.45` percentage points of top-1 tax in the comparison context). `HF-INT4-G16` leaves embeddings and `lm_head` bit-identical to BF16 and runs inside stock vLLM without engine modifications.

## 8. Grouped MoE Prefill and Native Xe2 Level Zero Kernels

Early MoE serving hit high memory bandwidth while remaining slow because per-(token, slot) kernels re-read expert weights repeatedly. Moving prefill (`M >= 16`) to device-side expert bucketing, rotating each activation once, and applying each unpacked 64-wide weight panel to up to 16 token rows cut weight traffic by more than 11x:

| MoE Layer Shape | Pair (ms, eager) | Grouped (ms, eager) | Eager Speedup | Graph Speedup | Pair Weight Read | Grouped Weight Read |
|---|---:|---:|---:|---:|---:|---:|
| Gemma-4-26B (`E=128, topk=8, H=2816, I=704`) | 24.45 | 7.17 | **3.41x** | **3.52x** | 12.12 GiB | 0.91 GiB |
| Qwen3.6-35B (`E=256, topk=8, H=2048, I=512`) | 15.10 | 4.62 | **3.27x** | **3.46x** | 6.42 GiB | 0.58 GiB |

All 52 native kernels compile cleanly with `ocloc` into 256-GRF prefill and 128-GRF spill-free decode zebins (0 register spills verified by `.ze_info` inspection before atomic publication). Cross-checking `bmg_g21` (Arc Pro B60 / B50 / B580) with `HF_INT4_G16_OCLOC_DEVICE=bmg_g21` also compiles all 52 kernels spill-free.

![Live B70 Serving Dense and MoE](figures/chart5_live_b70_serving_dense_and_moe.png)

## 9. Closed-Loop Full-Hessian GPTQ v2 (`v0.4.1`) and Live B70 Serving

`quantize_gptq.py` implements sequential closed-loop Full-Hessian uncentered GPTQ (`full_h_uncentered_gptq_v1`) over both dense linears and MoE routed experts, with `--min-expert-tokens auto` (`max(64, hidden_size)`), stability guards, and full resume pins (`code_sha256` and corpus digests).

### 9.1 Three Bit-Verified Checkpoints on 1x Intel Arc Pro B70 (230 W)

| Model | Architecture | HF Checkpoint (SHA-256 Verified) | KL Reduction vs RTN | Served vs Offline PPL (`tol 1%`) | 26-Item Greedy Battery | Live Decode (`tok/s`, n=3 med) |
|---|---|---|---|---|---|---|
| **Qwen3.8-27B** | Dense 27B | [`Qwen3.8-27B-HF-INT4-G16-GPTQ`](https://huggingface.co/SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ) (`2,191` tensors) | Beats shipped GPTQ-G128 | Verified | **22/26** *(EXL3: 21/26)* | `30.86` to `22.15` (`0` to `128K`, fp8 KV) |
| **Nanbeige4.3-33B** | Dense 33B | [`Nanbeige4.3-33B-HF-INT4-G16-GPTQ`](https://huggingface.co/SergiioB/Nanbeige4.3-33B-HF-INT4-G16-GPTQ) (`1,199` tensors) | **-62.6%** WT2 / **-61.7%** Code (W4A16), **-49.6% / -55.0%** (W4A8) | **PASS** (`0.58%` WT2, `0.26%` Code) | `20/26` *(no same-session BF16 ref)* | `27.63` to `23.19` (`0` to `32K`, reasoning, fp8 KV) |
| **Gemma-4-26B-A4B-it** | 128-Expert MoE (4B active) | [`gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ`](https://huggingface.co/SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ) (`35,923` tensors) | **-68.0%** WT2 / **-69.9%** Code / **-66.7%** OOD Chat (`V2_GPTQ_AUTO`) | **PASS** (`0.74%` WT2, `0.76%` Code, 2 boots identical) | **20/26 vs 17/26 RTN** (`3 fixed, 0 broken`) | **86.04 / 58.24 / 40.49** (`0 / 8K / 32K`, `auto` KV) |

### 9.2 Dense Qwen3.8-27B Live Comparison vs Shipped GPTQ-G128

On `Qwen3.8-27B`, `HF-INT4-G16` trades 10% to 12% single-stream decode speed for 25% to 28% faster long-context prefill and slightly higher quality on the 329-item benchmark (`test`: `78/82` vs `76/82`; `instruction following`: `35/55` vs `33/55`; `structured output`: `55/55` both):

| Arm and Context | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Energy (J/output tok) |
|---|---:|---:|---:|---:|
| HF-G16 short | 0.115 | 548.4 | 29.48 | 7.86 |
| GPTQ-G128 short | 0.114 | 559.3 | 33.42 | 6.91 |
| HF-G16 8K | 3.371 | **2,364.4** | 28.38 | 11.11 |
| GPTQ-G128 8K | 4.310 | 1,849.1 | 31.95 | 11.03 |
| HF-G16 32K | 15.842 | **2,054.4** | 26.26 | **22.94** |
| GPTQ-G128 32K | 19.920 | 1,633.8 | 29.20 | 25.68 |

### 9.3 Solving Gemma-4-26B-A4B-it MoE Parity and Speed (`v0.4.1`)

Our first Gemma-4 MoE run (`2026-11-30`) hit two blockers that we diagnosed and fixed in `v0.4.1`:

1. **Off-distribution calibration and offline/served arm mismatch:** Even with `<bos>`, raw prose/code puts instruction-tuned `google/gemma-4-26B-A4B-it` out of distribution (`BF16 WT2 PPL = 29,406.8`), and offline `V2_GPTQ_W4A8` quantized routed experts to W4A8 while live `HF_INT4_G16_MODE=auto` runs dense W4A8 plus experts W4A16. Adding `--chat-template` (`eval_start_pos = 19`) and the `V2_GPTQ_AUTO` scoring arm brought BF16 PPL to `25.49` (WT2) and `12.17` (Code).
2. **Interleaved same-session A/B (`GPTQ_1` -> `RTN_ctrl` -> `GPTQ_2`, 1x B70, 230 W, `--kv-cache-dtype auto`):**
   - **Offline causal KL (`V2_GPTQ_AUTO` vs `RTN_W4A16`, all paired 95% CIs exclude zero, `P(A < B) = 1.000`):** WT2 `0.1438` to `0.0460` (`-68.0%`, top-1 `88.49%` to `93.61%`), Code `0.1863` to `0.0561` (`-69.9%`, top-1 `88.79%` to `94.02%`), OOD Chat `1.3569` to `0.4512` (`-66.7%`, top-1 `71.36%` to `83.78%`).
   - **Served vs offline PPL parity (`tol 1.0%`):** Both `GPTQ_1` and `GPTQ_2` scored `WT2 24.7174` vs `24.9014` (`0.739%`) and `Code 12.2540` vs `12.1614` (`0.761%`), identical to four decimal places across independent container boots. `RTN_ctrl` also passed (`0.323%` WT2, `0.983%` Code).
   - **Paired 26-item greedy battery (`seed 4242`):** `RTN_ctrl` scored `17/26` (`exact 3/5`, `tool 5/12`) while both `GPTQ_1` and `GPTQ_2` scored **`20/26`** (`exact 4/5`, `tool 7/12`): **3 fixed** (`exact.string.transform`, `tool.email.arrays_and_body`, `tool.refusal.no_applicable_tool`), **0 broken**, and `GPTQ_1` vs `GPTQ_2` had `0 fixed, 0 broken`.
   - **Depth ladder (`0 / 8K / 32K`, model-card sampling, 256 output tokens, n=3 medians):**

| Interleaved Arm (`--kv-cache-dtype auto`) | 0K Decode / TTFT / J/tok | 8K Decode / TTFT / J/tok | 32K Decode / TTFT / J/tok |
|---|---|---|---|
| **GPTQ_1** | **86.04 tok/s** / 0.069 s / 2.04 | **58.24 tok/s** / 11.91 s / 11.81 | **40.49 tok/s** / 152.30 s / 112.45 |
| RTN_ctrl | 85.83 tok/s / 0.069 s / 2.04 | 58.23 tok/s / 11.90 s / 11.80 | 40.62 tok/s / 152.38 s / 112.27 |
| **GPTQ_2** | **86.02 tok/s** / 0.068 s / 2.04 | **58.24 tok/s** / 11.89 s / 11.79 | **40.56 tok/s** / 151.48 s / 111.64 |
| *Superseded 2026-11-30 (`fp8` KV)* | *78.49 tok/s / 0.071 s / 2.18* | *24.18 tok/s / 18.84 s / n/a* | *10.90 tok/s / 234.95 s / 202.20* |

Switching from `fp8` KV to `auto` KV delivers `2.41x` faster 8K decode, `3.71x` faster 32K decode, and `44%` lower 32K request energy (`202.20` to `112.45 J/tok`) with zero throughput regression between RTN and GPTQ.

## 10. Methodology, Guardrails, and Bugs Caught by Review

Adversarial review caught real defects before publication:

- **Broken non-causal oracle (early Wave 2):** Initial KL numbers were discarded after discovering a non-causal mask in the first oracle. Every number in this report uses verified causal scoring.
- **Left-padding BiasCorr bug:** Calibration means accidentally included left-padding tokens in an early branch; fixing padding masks changed sidecar behavior cleanly.
- **OLMoE FP32 accumulation:** Narrow BF16 accumulation caused MoE numerical drift until switched to FP32 reduction.
- **384-token GSM8K truncation artifact (`Exp20`):** Turned an apparent 3-bit BiasCorr gain (`41` to `48`) into a clean null result (`58/60` vs `57/60`) at 1,024 tokens, while confirming the 2-bit rescue survived.
- **BOS-less and raw-text `-it` calibration (`v0.4.1`):** Caught by failing the strict `<1%` served-vs-offline PPL parity gate (`11.19%` and `5.10%`) instead of shipping an unverified checkpoint.
- **Full GPU test suite:** `970 passed, 1 skipped, 0 failed` in `516.71 s` on `v0.4.1`, including fail-closed admission tests for unknown tensor types, bad sidecar keys, missing BOS, bad `eval_start_pos`, and MoE `TP > 1` refusal.

## 11. Reproducing on Stock vLLM XPU and Community Hardware Call

On stock `vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7`:

```bash
# 1. Install out-of-tree plugin (no engine fork)
pip install --no-deps git+https://github.com/SergiioB/vllm-hf-int4-g16-xpu@v0.4.1

# 2. Optional: if your GPU is BMG-G21 (Arc Pro B60 / B50 / B580), rebuild native zebins:
# HF_INT4_G16_OCLOC_DEVICE=bmg_g21 bash hf_int4_g16_xpu/native/build_kernels.sh

# 3. Serve Gemma-4-26B-A4B-it MoE (always use --kv-cache-dtype auto on Gemma-4)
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

### Explicit Scope Boundaries and Community Call

- **Measured hardware:** Only Intel Arc Pro B70 (`BMG-G31`, 32 GB, 230 W). Arc Pro B60 (`24 GB`), B50/B65 (`16 GB`), and B580 share the same Xe2 DPAS/ISA and compile `52/52` spill-free `bmg_g21` kernels with `ocloc`, but remain unmeasured on real cards.
- **MoE tensor parallelism:** Single-GPU (`--tensor-parallel-size 1`) only. The plugin refuses MoE `TP > 1`.
- **Dense multi-card `TP=2/4/8`:** Unverified on `v0.4.1`. Native W4A16 coverage ends at `M=8`, so `HF_INT4_G16_BACKEND=native` fails vLLM TP=2 profiling at `M=2048`.
- **Speculative decoding:** Stock MTP2 on `Qwen3.8-27B` is lossy at `>=8K` (`1/4` greedy exact), INT4 DFlash2 is lossy (`0/2`), and `build_draft_head.py` ships the opt-in reduced-vocab INT4 draft-head builder/verifier only.
- **Contribute your rig's results:** Have a **B50, B60, B65, B70, or 4x/8x multi-GPU rig**? Follow [`docs/COMMUNITY-TESTING.md`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/blob/main/docs/COMMUNITY-TESTING.md) and open a PR using [`community-reports/TEMPLATE.md`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/blob/main/community-reports/TEMPLATE.md).
