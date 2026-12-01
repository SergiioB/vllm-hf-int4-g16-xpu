# Community Hardware Report: `<COUNT>x <GPU MODEL>` (`<YOUR_HANDLE>`)

> Copy this file to `community-reports/YYYY-MM-DD-<gpu-slug>-<handle>.md`, fill in what you ran (leave untested sections as `not tested`), strip private paths/IPs, and open a PR. Both passes and failures are welcome!

## 1. Environment & Hardware Shape

| Field | Value |
|---|---|
| Date | `YYYY-MM-DD` |
| Contributor | `@your-github-handle` |
| GPU model & count | e.g. `1× Intel Arc Pro B60 (24 GB)` / `4× Intel Arc Pro B70 (32 GB)` |
| Power cap (if set) | e.g. `stock` / `200 W` / `230 W` |
| Host OS & Linux kernel | e.g. `Ubuntu 24.04, kernel 6.14.x` |
| PCIe link (per card) | e.g. `PCIe Gen4 x16` (or `unknown`) |
| Container image | e.g. `vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4...` |
| Plugin commit / tag | e.g. `v0.4.1` / `git rev-parse --short HEAD` |
| Native kernel build | `prebuilt bmg_g31` / `rebuilt with HF_INT4_G16_OCLOC_DEVICE=bmg_g21` / `triton fallback` |

## 2. Native Kernel Build & GPU Pytest

- **`build_kernels.sh` result (if rebuilt):** `PASS` / `FAIL` / `skipped (used prebuilt)`
- **`pytest tests/ -q` summary line:**
  ```text
  paste exact pytest summary line here (e.g. 970 passed, 1 skipped in ...s)
  ```
- **Any failures or warnings:**
  ```text
  none (or paste failing test names & short traceback)
  ```

## 3. Live vLLM Serving (Optional)

| Field | Value |
|---|---|
| Model & HF revision | e.g. `SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ` (`rev ...`) |
| Backend & mode | e.g. `HF_INT4_G16_BACKEND=native HF_INT4_G16_MODE=auto` |
| Tensor parallel size | `1` / `2` / `4` / `8` |
| KV cache dtype | `auto` / `fp8` |
| `--max-model-len` | e.g. `16384` / `32768` |
| Prefix cache | `disabled` / `enabled` |
| Concurrency | `1` / `...` |
| Exact `vllm serve` command | *(paste sanitized command below)* |

```bash
# Exact sanitized vllm serve command
```

### Measured Numbers (only fill what you measured)

| Prompt depth | Output tokens | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Notes (cold/warm, samples) |
|---|---:|---:|---:|---:|---|
| `0K` (~100 tok) | | | | | |
| `8K` | | | | | |
| `32K` | | | | | |

- **Served PPL parity (`tools/served_ppl_check.py`), if run:** `not tested` / `PASS (...)` / `FAIL (...)`
- **Triton fallback warnings in vLLM log:** `0` / *(paste warning line)*

## 4. What Worked, What Broke, & Notes

- **Overall verdict:** `PASS` / `PARTIAL` / `FAIL`
- **Key observations / bugs / OOM limits / suggestions:**
  - ...
