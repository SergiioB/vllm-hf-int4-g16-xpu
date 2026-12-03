# Deferred: a native C++/Level Zero engine for Xe2 (`hf-int4-serve`)

Status: deferred. Do not start it before plugin v0.5.0, cookbook v1.28.0, optimisation skill v3.16.0 and xecores.com have shipped and been checked.

## Why

v0.5.0 runs its compute in native Level Zero zebins (INT4 decode, Digit-DPAS prefill, grouped MoE, compressed-KV decode). The host side is still Python, PyTorch and vLLM. Measured costs on one B70 in v0.5.0:

- Boot: about 150 s for Gemma-4-26B-A4B from a warm compile cache (`booted in 156.6 s` for the 262,144-token arm).
- Single-request decode on Gemma-4-26B-A4B: 92 tok/s at 0K context with BF16 KV.

Not measured: how much of that decode time is host overhead, and how much VRAM PyTorch and vLLM hold beyond weights and KV. Measure both before claiming a speedup for a native engine.

## Scope

1. One C++ binary on `libze_loader`. No Python, PyTorch or vLLM at run time.
2. Reads published **XeBit** checkpoints (`XeBit4` / `HF-INT4-G16` safetensors unchanged, plus upcoming `XeBit3` / `XeBit2.5` / `XeBit2` tiers; see [`docs/XEBIT-FORMAT.md`](XEBIT-FORMAT.md)).
3. Loads the same zebins this plugin ships for `bmg_g31` and `bmg_g21`.
4. Records a whole decode step in one command list: no host round trip per layer.
5. Multi-GPU through Level Zero peer copies (with host-USM fallback) instead of oneCCL. Guardrails from community 4× B70 Level Zero findings ([#8](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/issues/8)):
   - Query `zeDeviceCanAccessPeer` at init and fall back to host-staged USM exchange whenever peer access is unavailable (`0`, e.g., non-P2P boards or Windows Level Zero).
   - Any kernel polling a host-USM flag must issue a system-scope acquire fence on every iteration (and carry a stale-word conformance test); avoid GPU-side spin-waits that block other queues on B70's single compute engine.
   - Keep one Level Zero context per card (one process or dedicated thread per card); do not contend multiple threads launching into one shared context.
6. An OpenAI-compatible HTTP server with a tokenizer.
7. First models: Gemma-4-26B-A4B, Qwen3.8-27B and Nanbeige4.3-33B, the three v0.5.0 routes.
8. Linux and Windows builds.

## Gates (the cookbook's release gates)

- Served PPL within 0.5% of this plugin on the same rows, with a per-item diff.
- NIAH pass at each model's maximum context with compressed KV, and at most 1.0% served-PPL drift against BF16 KV.
- Zero spills from `ocloc` on `bmg_g31` and `bmg_g21`.
- A public repo that a stranger can build and reproduce from.
