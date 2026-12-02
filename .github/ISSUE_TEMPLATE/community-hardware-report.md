---
name: Community Hardware Report (B50 / B60 / B65 / B70 / Multi-GPU)
about: Submit test, pytest, or serving results from your Intel Arc Xe2 GPU rig
title: "[Hardware Report] <COUNT>x <GPU MODEL> — <PASS/PARTIAL/FAIL>"
labels: hardware-report
assignees: ''
---

> Prefer opening a PR? Copy [`community-reports/TEMPLATE.md`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/blob/main/community-reports/TEMPLATE.md) and follow [`docs/COMMUNITY-TESTING.md`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/blob/main/docs/COMMUNITY-TESTING.md). Otherwise, paste your findings right here!

### Hardware & Environment
- **GPU model & count:** (e.g., `1× Arc Pro B60 24 GB`, `1× Arc Pro B50 16 GB`, `4× Arc Pro B70 32 GB`)
- **Power cap / OS / Linux kernel:**
- **Docker image:** (e.g., `vllm/vllm-openai-xpu:v0.31.0`)
- **Plugin commit / tag:** (e.g., `v0.4.1`)
- **Native kernel build:** (`prebuilt bmg_g31` / `rebuilt bmg_g21` / `triton fallback`)

### `build_kernels.sh` & `pytest tests/ -q` Output
```text
Paste build result (if rebuilt) and pytest summary line / any failures here
```

### Live Serving & Speed (Optional)
- **Model & exact `vllm serve` flags (incl. `--kv-cache-dtype`, `--max-model-len`, `TP`):**
- **Measured decode / prefill / TTFT (with prompt depth, output tokens, concurrency, cold/warm):**

### Notes, Errors, or Tracebacks
```text
Paste any crashes, zeModuleCreate errors, OOM limits, or observations here (sanitize private paths/IPs)
```
