# XeBit — Intel Xe Quantization Format Family (`XeBit4`, `XeBit3`, `XeBit2.5`, `XeBit2`)

**XeBit** is the public name for our silicon-first quantization format family designed for **Intel Arc / Xe GPUs** (`Arc Pro B50`, `B60`, `B65`, `B70`, `Arc B580`, and future Xe3+ architectures).

One rule drives the naming: **make life simple for Intel users.** You should know in one glance what card a checkpoint fits and what precision tier it uses — without decoding internal lab codes like `HF-INT4-G16-GPTQ-BC`.

---

## 1. The XeBit Tier Lineup

| Tier | Status | Effective Bits | Weight Representation | Target Use Case on Intel Arc |
|---|---|---:|---|---|
| **`XeBit4`** | **Live** (`v0.6.0`, wire `hf_int4_g16/1` & `/2`) | **`4.255 bpw`** | Input-only Had128/Had64 + INT4 `[-8,7]` + UINT4 group-16 micro-scales + FP32 `d_row` + Full-H GPTQ (`W4A16` native fused decode, `W4A8` & `Digit-DPAS` XMX prefill) | Default high-quality tier: 9B–14B on 16 GB B50 / 12 GB B580; 26B–33B on 1× 32 GB B65/B70 or 2× 24 GB B60; MoE `EP=4` & dense `TP=4` on 4× B70 |
| **`XeBit3`** | **Live** (`v0.8.0`, wire `xebit3_g16/1`) | **`3.255 bpw`** | Input-only Had128/Had64 + asymmetric 3-bit `[-4,3]` (zero-waste `2b+1b` split) + UINT4 group-16 micro-scales + FP32 `d_row` + Full-H GPTQ (**native Level-Zero Xe2 fused `W3A16` + Digit-DPAS + `W3A8` XMX**, 0-spill on `bmg_g31`/`bmg_g21`) | Fit **27B dense** (`~9.23 GiB` decoder / `~14.6 GiB` vLLM total) on **1× 16 GB B50** with KV headroom, or save `-23.5%` weight memory on B60/B70 |
| **`XeBit<X.Y>m`** | **Live** (`v0.8.0`, wire `xebit_mixed/1`) | **Mixed** (e.g. `XeBit3.6m` = `3.595 bpw`) | Per-module mixed `XeBit4` (`bits=4`) + `XeBit3` (`bits=3`) inside standard `safetensors`, both running on **native Level-Zero Xe2 kernels** | Best quality-per-byte on 16 GB B50 / 24 GB B60 / 32 GB B70: beats 4-bit `GPTQ-G128` (`4.125 bpw`) on both WT2 (`-11.9%` KL) and Code (`-21.5%` KL) at **`10.19 GiB`** decoder |
| **`XeBit2.5` / `XeBit2`** | *Planned* | **`2.25–2.5 bpw`** | Input-only Had128 + 2-bit `[-2,1]` + G16 micro-scales (`W2A8` `q*u ∈ [-32,16]` direct `int8` XMX) + mixed-tier protection for bottlenecks | Fit 70B–180B dense & MoE models on 1–2× B70 without `R_out⁻¹` or LUT stalls |

All XeBit checkpoints ship in **standard Hugging Face `safetensors`** with a verifiable `tensor_sha256_manifest.json` — no proprietary single-file container required.

---

## 2. Public Hugging Face Naming Convention

New public checkpoints follow one short, consistent pattern:

```text
<Model>-XeBit<tier>
```

Examples:
- [`SergiioB/Qwen3.8-27B-XeBit3.6m`](https://huggingface.co/SergiioB/Qwen3.8-27B-XeBit3.6m) *(live — `d8abebb36c491cf5e1fa6a28b585dfd4fb688a9d`)*
- [`SergiioB/Qwen3.8-27B-XeBit3`](https://huggingface.co/SergiioB/Qwen3.8-27B-XeBit3) *(live — `dbb977dd21ab83a457cf7f6b6daa77ea2ee3f5dc`)*
- [`SergiioB/Qwen3.8-27B-DFlash2-XeBit4`](https://huggingface.co/SergiioB/Qwen3.8-27B-DFlash2-XeBit4) *(live — `a07cab35a0b0b641d12245f68fb91fe7a9317143`, DFlash-2 drafter + `lm_head_hfg16_int4_k32768.safetensors`)*
- `SergiioB/Qwen3.5-9B-XeBit4` *(planned)*
- `SergiioB/Nemotron-3.5-Bolt-74B-XeBit2.5` *(planned)*

**What stays out of the repo name:** `-HF-`, `-G16`, `-GPTQ`, `-BC`, `-sym`. Calibration details, solver mode (`full_h_uncentered_gptq_v1`), Hadamard block rule, and per-tensor SHA-256 digests live inside `quantization_config.json`, `tensor_sha256_manifest.json`, and the model card.

---

## 3. 100% Backward Compatibility with Existing `HF-INT4-G16` Checkpoints

**Nothing breaks.** Existing checkpoints and scripts continue working unchanged:

| Earlier Public Name | Official XeBit Tier | Wire `format_version` |
|---|---|---|
| `SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ` (and `-BC`) | **`XeBit4`** | `hf_int4_g16/1` |
| `SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ` | **`XeBit4`** | `hf_int4_g16/2` |
| `SergiioB/Nanbeige4.3-33B-HF-INT4-G16-GPTQ` | **`XeBit4`** | `hf_int4_g16/1` |

- On disk, `XeBit4` checkpoints continue using `format_version: "hf_int4_g16/1"` (dense Had128) or `"hf_int4_g16/2"` (Had64 / MoE) so every `v0.4.x–v0.6.x` install loads them identically.
- Starting in **`v0.6.0`**, the vLLM plugin registers `"xebit"` and `"xebit4"` alongside `"hf_int4_g16"` (all three resolve to the exact same fail-closed loader and native Xe2 kernels).
- In Python, `hf_int4_g16_xpu.xebit_tier_for_version(format_version)` maps wire versions to their public XeBit tier (`"XeBit4"`) and fails closed on unknown versions.

---

## 4. Quick Intel Arc Fit Guide (`v0.8.0` — `XeBit4`, `XeBit3.6m`, `XeBit3`)

| GPU | VRAM | `ocloc` Target | What Fits Comfortably Today |
|---|---|---|---|
| **Arc B580** | 12 GB | `bmg_g21` (rebuild) | Up to ~9B (`XeBit4`) or 4B |
| **Arc Pro B50** | 16 GB | `bmg_g21` (rebuild) | **27B dense** via [`Qwen3.8-27B-XeBit3`](https://huggingface.co/SergiioB/Qwen3.8-27B-XeBit3) (`9.23 GiB` decoder / `~14.6 GiB` vLLM total) or [`Qwen3.8-27B-XeBit3.6m`](https://huggingface.co/SergiioB/Qwen3.8-27B-XeBit3.6m) (`10.19 GiB` decoder), plus 9B–14B `XeBit4` |
| **Arc Pro B60** | 24 GB | `bmg_g21` (rebuild) | 1× card: **`Qwen3.8-27B-XeBit3.6m`** / **`XeBit3`** with wide KV, `Gemma-4-26B-A4B` (`~15 GiB`); 2× cards (`TP=2`): `Qwen3.8-27B` / `Nanbeige4.3-33B` (`XeBit4`) |
| **Arc Pro B65 / B70** | 32 GB | `bmg_g31` (prebuilt) | 1× card: `Qwen3.8-27B` (`XeBit4` / `XeBit3.6m` / `XeBit3` + [`DFlash2-XeBit4`](https://huggingface.co/SergiioB/Qwen3.8-27B-DFlash2-XeBit4) in [`xe-serve v0.2.0`](https://github.com/SergiioB/xe-serve/releases/tag/v0.2.0)), `Gemma-4-26B-A4B`, `Nanbeige4.3-33B`; 4× cards: MoE `EP=4` & dense `TP=4` |
