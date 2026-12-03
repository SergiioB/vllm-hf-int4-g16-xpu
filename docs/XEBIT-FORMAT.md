# XeBit — Intel Xe Quantization Format Family (`XeBit4`, `XeBit3`, `XeBit2.5`, `XeBit2`)

**XeBit** is the public name for our silicon-first quantization format family designed for **Intel Arc / Xe GPUs** (`Arc Pro B50`, `B60`, `B65`, `B70`, `Arc B580`, and future Xe3+ architectures).

One rule drives the naming: **make life simple for Intel users.** You should know in one glance what card a checkpoint fits and what precision tier it uses — without decoding internal lab codes like `HF-INT4-G16-GPTQ-BC`.

---

## 1. The XeBit Tier Lineup

| Tier | Status | Effective Bits | Weight Representation | Target Use Case on Intel Arc |
|---|---|---:|---|---|
| **`XeBit4`** | **Live today** (`v0.6.0`, wire format `hf_int4_g16/1` & `/2`) | **`4.255 bpw`** | Input-only Had128/Had64 + symmetric INT4 + UINT4 group-16 micro-scales + FP32 `d_row` + Full-H GPTQ (`W4A16` fused decode, `W4A8` & `Digit-DPAS` XMX prefill) | Default high-quality tier: 9B–14B on 16 GB B50 / 12 GB B580; 26B–33B on 1× 32 GB B65/B70 or 2× 24 GB B60; MoE `EP=4` & dense `TP=4` on 4× B70 |
| **`XeBit3`** | *Planned (next)* | **`~3.125 bpw`** | Input-only Had128/Had64 + symmetric 3-bit + group-32 micro-scales + Full-H GPTQ → direct signed `INT8` XMX DPAS (no output `R_out⁻¹`) | Fit 27B–35B dense on 1× 24 GB B60 or 16 GB B50, and lift decode bandwidth ~25–30% on B70 |
| **`XeBit2.5` / `XeBit2`** | *Planned* | **`2.5 / 2.0 bpw`** | Xe2-native subgroup-16 column-strided lookup-free trellis → `INT8` XMX DPAS + gated `BiasCorr` | Fit 70B–180B dense & MoE models on 1–2× B70 without slow FP16 LUT unpacking |
| **`XeBit<X.Y>m`** | *Planned* | **Mixed** (e.g. `XeBit3.2m`) | Per-layer / per-expert mixed tier inside standard `safetensors` (`XeBit4` attention/hot experts + `XeBit3`/`XeBit2.5` cold experts) | Best quality-per-byte for large MoE models (`70B–180B+`) |

All XeBit checkpoints ship in **standard Hugging Face `safetensors`** with a verifiable `tensor_sha256_manifest.json` — no proprietary single-file container required.

---

## 2. Public Hugging Face Naming Convention

New public checkpoints follow one short, consistent pattern:

```text
<Model>-XeBit<tier>
```

Examples:
- `SergiioB/Qwen3.5-9B-XeBit4`
- `SergiioB/Gemma-4-26B-A4B-it-XeBit4`
- `SergiioB/Qwen3.8-27B-XeBit3` *(planned)*
- `SergiioB/Nemotron-3.5-Bolt-74B-XeBit2.5` *(planned)*
- `SergiioB/Qwen3.8-Flash-Next-XeBit3.2m` *(planned)*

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

## 4. Quick Intel Arc Fit Guide (`XeBit4` today)

| GPU | VRAM | `ocloc` Target | What Fits Comfortably Today (`XeBit4`) |
|---|---|---|---|
| **Arc B580** | 12 GB | `bmg_g21` (rebuild) | Up to ~9B (`Qwen3.5-9B-XeBit4` ~7.2 GiB text-only + ~68K–170K KV) or 4B |
| **Arc Pro B50** | 16 GB | `bmg_g21` (rebuild) | Up to ~9B–14B (`Qwen3.5-9B-XeBit4` + up to 262K KV with `turboquant_k8v4`) |
| **Arc Pro B60** | 24 GB | `bmg_g21` (rebuild) | 1× card: `Gemma-4-26B-A4B` (`~15 GiB`); 2× cards (`TP=2`): `Qwen3.8-27B` / `Nanbeige4.3-33B` |
| **Arc Pro B65 / B70** | 32 GB | `bmg_g31` (prebuilt) | 1× card: `Gemma-4-26B-A4B`, `Qwen3.8-27B`, `Nanbeige4.3-33B` (up to 262K ctx); 4× cards: MoE `EP=4` & dense `TP=4` |
