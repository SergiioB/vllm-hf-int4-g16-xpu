# Community Hardware Report: `1x Intel Arc Pro B65` (`tilleyjason-commits`) — Qwen3.8-27B

> Second file from the same 2026-12-03 host as `2026-12-03-1xb65-tilleyjason-commits.md`. That file is the Gemma row. This file is the Qwen3.8 row. Private host paths and addresses are omitted.

## 1. Environment & Hardware Shape

| Field | Value |
|---|---|
| Date | `2026-12-03` |
| Contributor | `@tilleyjason-commits` |
| GPU model & count | `1× Intel Arc Pro B65 (32 GB)`, PCI ID `8086:e222`, Battlemage G31 |
| Power cap (if set) | `200 W`, read from the kernel sensor. Draw during the run was not sampled. |
| Host OS & Linux kernel | Intel Core i7-14700F, Linux `7.2.15-4-omarchy`, `xe` |
| PCIe link (per card) | Host PEG negotiated `16.0 GT/s x16` (Gen4). The card switch upstream (`8086:e2ff`) also shows `16.0 GT/s x16`, max `32.0 GT/s x16`. The GPU function's own sysfs link reads `2.5 GT/s x1` (max also x1). That function reading is not treated as the slot width. |
| Container image | `vllm/vllm-openai-xpu@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7` |
| Plugin commit / tag | `v0.5.1` / `735628792440f7b7433bd18b01c9b0a11a988113` |
| Native kernel build | Release checkout used as-is. No `ocloc` rebuild was requested. The serve log does not print a `bmg_g31` load line, so "prebuilt binary ran" is not separately proven. |

Inside the container: vLLM `0.31.0`, PyTorch `2.14.0+xpu`, `ocloc` `26.27.39122.11`. One XPU: `Intel(R) Arc(TM) Pro B65 Graphics`. A second GPU on the host was not passed into the container.

This measurement is the `v0.5.1` checkout above. It is not a `v0.6.0` result.

## 2. Native Kernel Build & GPU Pytest

- **`build_kernels.sh` result (if rebuilt):** `skipped (release checkout used as-is; prebuilt target not separately proven)`
- **`pytest tests/ -q` summary line:**

  Not re-run for this model. Same plugin commit and image as the merged Gemma report. That file's line was:

  ```text
  1072 passed, 1 skipped, 45 warnings in 422.32s (0:07:02)
  ```

  Skip reason there: `tests/test_moe_gptq_cpu.py:265: verify_public_hf_checkpoint.py is not on this machine`.

- **Any failures or warnings:** no new pytest run, so no new failure list.

  The public checkpoint verifier was run separately against this Qwen checkout, outside pytest:

  ```text
  PASS: 2191/2191 tensor payloads and 15/15 non-weight files match bit-for-bit
  ```

  Revision checked: `6f9d85979264f248c360957e17994a20ca4ce5dd`. That is the community-page revision, not the older pins on the model card.

## 3. Live vLLM Serving (Optional)

| Field | Value |
|---|---|
| Model & HF revision | `SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ` (`6f9d85979264f248c360957e17994a20ca4ce5dd`) |
| Backend & mode | `HF_INT4_G16_BACKEND=native` `HF_INT4_G16_MODE=auto` `HF_INT4_G16_BIASCORR_MODE=default` |
| Tensor parallel size | `1` |
| KV cache dtype | `turboquant_k8v4` |
| `--max-model-len` | `32768` |
| Prefix cache | `disabled` |
| Concurrency | `1` (server `--max-num-seqs 4`) |
| Exact `vllm serve` command | below |

```bash
HF_INT4_G16_BACKEND=native HF_INT4_G16_MODE=auto HF_INT4_G16_BIASCORR_MODE=default \
HF_HUB_OFFLINE=1 ONEAPI_DEVICE_SELECTOR=level_zero:0 ZE_AFFINITY_MASK=0 \
VLLM_TARGET_DEVICE=xpu \
vllm serve /models/qwen \
  --served-model-name qwen3.8-27b-hf-int4-g16 \
  --host 127.0.0.1 --port 8091 \
  --tensor-parallel-size 1 \
  --max-model-len 32768 \
  --max-num-seqs 4 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.90 \
  --kv-cache-dtype turboquant_k8v4 \
  --no-enable-prefix-caching \
  --trust-remote-code \
  --reasoning-parser qwen3 \
  --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}'
```

`enforce_eager` was not passed. The engine captured graphs (`Graph capturing finished in 2 secs`).

This is the community ladder, not the model-card recipe. The card's serve line is `--max-model-len 131584 --kv-cache-dtype fp8 --gpu-memory-utilization 0.95`, with thinking-mode sampling and 512 output tokens, published from a B70 at 230 W. Those flags were not used.

Startup, from the same log:

- `hf_int4_g16: 496 quantized linear modules (0 with bias_corr); biascorr_mode=default mode=auto backend=native`
- `hf_int4_g16: registered Xe2TurboQuantAttentionBackend (SWA, mm_prefix, D=512, bounded Chunked-LSE)`
- `Using TurboQuant attention backend.`
- model load `17.07 GiB`, `12.933` s
- KV cache `6.73 GiB`, `236,274` tokens, maximum concurrency for 32,768 tokens: `7.21×`
- `Warming up Qwen GDN Triton kernels for model_type=qwen3_5_text.`
- device memory printed as `29.91/30.3 GiB`

### Measured Numbers (only fill what you measured)

Streaming `/v1/completions`, `temperature=0`, `ignore_eos=true`, `max_tokens=256`. Each cell is the median of three samples. All nine responses reported `completion_tokens: 256`. Prefill is prompt tokens / time to the first streamed text chunk. Decode is 256 / time after that chunk. The 32K prompt is 32,512 tokens so that 32,512 + 256 = 32,768. Prefix cache was off. Concurrency was 1.

| Prompt depth | Output tokens | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Notes (cold/warm, samples) |
|---|---:|---:|---:|---:|---|
| `0K` (100 tok) | 256 | 0.147 | 681.58 | 30.15 | median of 3, prefix cache off |
| `8K` (8192) | 256 | 4.822 | 1698.80 | 28.48 | median of 3, prefix cache off |
| `32K` (32512) | 256 | 23.378 | 1390.74 | 24.64 | median of 3, prefix cache off |

The 0K median TTFT is not the first sample. The first 0K sample was slower (TTFT 0.175 s, prefill 572 tok/s, decode 30.16 tok/s). Prefix cache was off, so that gap is warmup, not a cache hit. 8K TTFT samples were 4.823, 4.822, and 4.822 s. 32K TTFT samples were 23.410, 23.373, and 23.378 s. 32K decode samples were 24.645, 24.644, and 24.641 tok/s.

Chat canary, same server, before the ladder: `17 × 23` → `391`, `reasoning_tokens: 0`.

The server log warned that `generation_config.json` overrode the default sampling parameters to `temperature 1.0`, `top_k 20`, `top_p 0.95`. The ladder requests sent `temperature: 0`. The canary also sent `temperature: 0` and returned `391`.

- **Served PPL parity (`tools/served_ppl_check.py`), if run:** `not tested`
- **Triton fallback warnings in vLLM log:** not zero. These lines were present:

```text
TurboQuant is not yet compatible with FlashAttention >= 3. Overriding flash_attn_version to 2.
FlyDSL TQ decode launcher: unavailable (Torch not compiled with CUDA enabled). Falling back to SoA Triton decode.
Failed to import the DeepSelect extension (vllm._deepselect_C): No module named 'vllm._deepselect_C'
```

The FlyDSL line is the stock vLLM launcher noticing this image has no CUDA. It does not by itself say the plugin's Xe2 decode kernel was skipped. The log also does not print an XMX-dispatch line, so which decode kernel actually ran is not proven from these lines alone.

## 4. What Worked, What Broke, & Notes

- **Overall verdict:** `PASS`
- **Key observations / bugs / OOM limits / suggestions:**
  - All nine ladder requests returned 256 tokens. The kernel log for the serve window has no `xe` reset, fault, or OOM line.
  - This is a dense Qwen3.8-27B GPTQ row on the same card, image, and plugin commit as the merged Gemma report. It is not a second Gemma number.
  - This is not the model-card 128K / `fp8` / thinking-mode table, and not a 230 W B70 number.
  - It is also not the B70 BC row (`SergiioB/Qwen3.8-27B-HF-INT4-G16-BC`, `auto` KV, `--max-model-len 36864`). Different checkpoint, KV dtype, context, power cap, and GPU. Do not read these decode rates as a reproduction of that row.
  - Same caveat as the Gemma report: the serve log does not print a `bmg_g31` load line, and it does print the FlyDSL fallback line. Do not read this report as "0 Triton fallback warnings."
