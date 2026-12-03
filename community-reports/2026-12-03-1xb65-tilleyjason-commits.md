# Community Hardware Report: `1x Intel Arc Pro B65` (`tilleyjason-commits`)

> Filed from the 2026-12-03 run. Private host paths and addresses are omitted.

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

## 2. Native Kernel Build & GPU Pytest

- **`build_kernels.sh` result (if rebuilt):** `skipped (release checkout used as-is; prebuilt target not separately proven)`
- **`pytest tests/ -q` summary line:**

  Command was `python3 -m pytest tests/ -q -ra -p no:cacheprovider`. Plugin installed with `pip install --no-deps --no-build-isolation`. `HF_INT4_G16_BACKEND` was left unset.

  ```text
  1072 passed, 1 skipped, 45 warnings in 422.32s (0:07:02)
  ```

- **Any failures or warnings:**

  ```text
  SKIPPED [1] tests/test_moe_gptq_cpu.py:265: verify_public_hf_checkpoint.py is not on this machine
  ```

  No failures. The two CPU draft-head failures from the earlier `v0.4.1` eager B65 report did not recur. The 45 warnings are deprecations (`SwigPy*` and transformers `device=`), not kernel failures. The kernel log for the pytest window has no `xe` reset, fault, or OOM line.

## 3. Live vLLM Serving (Optional)

| Field | Value |
|---|---|
| Model & HF revision | `SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ` (`f216daa33b3b58263e8f168c53cbbcaf9755dc31`) |
| Backend & mode | `HF_INT4_G16_BACKEND=native` `HF_INT4_G16_MODE=auto` |
| Tensor parallel size | `1` |
| KV cache dtype | `turboquant_k8v4` |
| `--max-model-len` | `32768` |
| Prefix cache | `disabled` |
| Concurrency | `1` (server `--max-num-seqs 4`) |
| Exact `vllm serve` command | below |

```bash
HF_INT4_G16_BACKEND=native HF_INT4_G16_MODE=auto \
HF_HUB_OFFLINE=1 ONEAPI_DEVICE_SELECTOR=level_zero:0 ZE_AFFINITY_MASK=0 \
VLLM_TARGET_DEVICE=xpu \
vllm serve /models/gemma \
  --served-model-name gemma-4-26b-a4b-it-hf-int4-g16 \
  --host 127.0.0.1 --port 8091 \
  --tensor-parallel-size 1 \
  --max-model-len 32768 \
  --max-num-seqs 4 \
  --gpu-memory-utilization 0.90 \
  --kv-cache-dtype turboquant_k8v4 \
  --no-enable-prefix-caching \
  --trust-remote-code \
  --enable-auto-tool-choice \
  --tool-call-parser gemma4 \
  --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}'
```

`enforce_eager` was not passed. The engine compiled and captured graphs.

Startup, from the same log:

- `hf_int4_g16: registered Xe2TurboQuantAttentionBackend (SWA, mm_prefix, D=512, bounded Chunked-LSE)`
- coverage verified: 205 linear and 30 expert modules
- model load 14.03 GiB, 11.4 s
- KV cache 10.25 GiB, 200,260 tokens, maximum concurrency for 32,768 tokens: 6.11×
- engine init 48.94 s, of which compilation 20.14 s

### Measured Numbers (only fill what you measured)

Streaming `/v1/completions`, `temperature=0`, `ignore_eos=true`, `max_tokens=256`. Each cell is the median of three samples. All nine requests returned 256 tokens. Prefill is prompt tokens / time to the first streamed text chunk. Decode is 256 / time after that chunk. The 32K prompt is 32,512 tokens so that 32,512 + 256 = 32,768. That is not the 31,032-token prompt in the B70 model-card table. Sampling is greedy, not the model-card `temperature 1.0 / top_p 0.95 / top_k 64`.

| Prompt depth | Output tokens | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Notes (cold/warm, samples) |
|---|---:|---:|---:|---:|---|
| `0K` (100 tok) | 256 | 0.052 | 1919.41 | 79.35 | median of 3, prefix cache off |
| `8K` (8192) | 256 | 5.193 | 1577.39 | 69.74 | median of 3, prefix cache off |
| `32K` (32512) | 256 | 51.511 | 631.16 | 59.06 | median of 3, prefix cache off |

The 0K median TTFT is the middle sample. The first 0K sample was slower (TTFT 0.115 s, prefill 867 tok/s). The next two were 0.050 s and 0.052 s. Decode did not move (79.35, 79.34, 79.35). Prefix cache was off, so that gap is warmup, not a cache hit.

8K decode samples: 69.74, 69.77, 69.72. 32K decode samples: 58.99, 59.12, 59.06. 32K TTFT samples: 51.44, 51.51, 51.54 s.

Chat canary, same server, before the ladder: `17 × 23` → `391`.

- **Served PPL parity (`tools/served_ppl_check.py`), if run:** `not tested`
- **Triton fallback warnings in vLLM log:** not zero. These lines were present:

```text
Gemma4 model has heterogeneous head dimensions {'sliding_attention': 256, 'full_attention': 512}. FA4 not available, forcing TRITON_ATTN backend.
Using Triton backend.
FlyDSL TQ decode launcher: unavailable (Torch not compiled with CUDA enabled). Falling back to SoA Triton decode.
```

The FlyDSL line is the stock vLLM launcher noticing this image has no CUDA. It does not by itself say the plugin's Xe2 decode kernel was skipped. The log also does not print an XMX-dispatch line, so which decode kernel actually ran is not proven from these lines alone.

## 4. What Worked, What Broke, & Notes

- **Overall verdict:** `PASS`
- **Key observations / bugs / OOM limits / suggestions:**
  - 32K finished. About 56 s per sample. The kernel log for the serve window has no `xe` reset, fault, or OOM line.
  - This is not the earlier eager B65 report (`v0.4.1`, 26.22 / 19.18 tok/s at 100 / 8192, 32K timed out at 600 s with a teardown reset).
  - This is not a B70 number. Published TurboQuant defaults on one 230 W B70 are higher, and the prompt lengths are not identical.
  - Do not read this report as "0 Triton fallback warnings." The three lines above were in the serve log.
