# Community Hardware Report: `4x Intel Arc Pro B70` — Nanbeige4.3-33B dense scaling (`@seth586`)

> Third report from the same 4x B70 host. The first covers dense `Qwen3.8-27B` and concluded TP=2 was
> optimal with TP=4 a 5x decode regression; the second covers MoE `gemma-4-26B-A4B-it` where plain TP
> is refused and EP=4 wins. This third data point **overturns the generalisation I drew from the
> first**: `Nanbeige4.3-33B` is also a dense INT4-G16 model on the same host and flags, and it scales
> cleanly to TP=4 (2.3-2.8x single-card throughput, best measured decode of any configuration).
>
> The honest conclusion is therefore not "dense models want TP=2" but **"TP scaling on this stack is
> architecture-dependent, and must be measured per model."** Treat the first report's TP=2
> recommendation as specific to `Qwen3.8-27B`, not as guidance for dense models in general.

## 1. Environment & Hardware Shape

| Field | Value |
|---|---|
| Date | `2026-12-03` (UTC) |
| Contributor | `@seth586` |
| GPU model & count | `4x Intel Arc Pro B70 (32 GB, BMG-G31, 8086:e223)` |
| Power cap (if set) | `230 W per card, stock (not modified)` |
| Host OS & Linux kernel | `Ubuntu 26.10, kernel 7.3.0-11-generic` |
| CPU / RAM | `AMD EPYC 9384X 32-core (64 threads) / 184 GiB` |
| PCIe link (per card) | `PCIe Gen5 x16 (32 GT/s x16)` |
| Container image | `vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7` |
| Plugin commit / tag | `v0.5.0` — `61ca464` on `release/v0.5.0` (PR #7, unmerged at time of writing) |
| Native kernel build | `prebuilt bmg_g31 (no rebuild; B70 is BMG-G31)` |

Identical host, image, plugin commit, and launch flags to the other two reports, so all three are
directly comparable.

## 2. Native Kernel Build & GPU Pytest

- **`build_kernels.sh` result (if rebuilt):** `skipped (used prebuilt bmg_g31 kernels)`
- **`pytest tests/ -q` summary line:**
  ```text
  1072 passed, 1 skipped, 45 warnings in 523.96s (0:08:43)
  ```
  Run against the same `v0.5.0` commit on this host; the suite is not model-specific.
- **Any failures or warnings:** `no failures`

## 3. Live vLLM Serving

| Field | Value |
|---|---|
| Model & HF revision | `SergiioB/Nanbeige4.3-33B-HF-INT4-G16-GPTQ` (`rev 51a0a8570b82715f057f47e700ceb03e1fbb781a`) |
| Architecture | `LlamaForCausalLM` (dense, plain attention) |
| Backend & mode | `HF_INT4_G16_BACKEND=auto HF_INT4_G16_MODE=auto` |
| Tensor parallel size | `1`, `2`, `4` |
| KV cache dtype | `fp8` |
| `--max-model-len` | `16384` |
| Prefix cache | `disabled` |
| Concurrency | `1` and `4` |

```bash
# Identical to the Qwen3.8-27B dense report except the model path.
docker run -d --name vllm-nb \
  --device /dev/dri:/dev/dri -v /dev/dri/by-path:/dev/dri/by-path:ro \
  --ipc=host --shm-size 8g --cap-add SYS_PTRACE --network host \
  -v /models:/models \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -e CCL_SYCL_ALLREDUCE_SIMPLE_THRESHOLD=4294967296 \
  -e CCL_SYCL_REDUCE_SCATTER_SIMPLE_THRESHOLD=4294967296 \
  -e CCL_SYCL_ALLGATHERV_SIMPLE_THRESHOLD=4294967296 \
  -e CCL_SYCL_ALLTOALL_TMP_BUF=1 -e CCL_KVS_IFACE=lo -e FI_TCP_IFACE=lo -e VLLM_HOST_IP=127.0.0.1 \
  -e HF_INT4_G16_BACKEND=auto -e HF_INT4_G16_MODE=auto \
  <image> \
  --model /models/nanbeige43-33b-int4 --served-model-name nanbeige43-33b \
  --host 127.0.0.1 --port 18768 --tensor-parallel-size <N> \
  --max-model-len 16384 --max-num-seqs 4 --gpu-memory-utilization 0.90 \
  --kv-cache-dtype fp8 --no-enable-prefix-caching --trust-remote-code \
  --max-num-batched-tokens 1024
```

### Measured Numbers

| Aggregate output tok/s | TP=1 | TP=2 | TP=4 | TP=2/TP=1 | TP=4/TP=2 |
|---|---:|---:|---:|---:|---:|
| 128 in, conc 1 | 27.96 | 49.40 | **77.79** | 1.77x | 1.57x |
| 128 in, conc 4 | 84.98 | 152.25 | **232.59** | 1.79x | 1.53x |
| 8192 in, conc 1 | 13.59 | 21.38 | **33.15** | 1.57x | 1.55x |
| 8192 in, conc 4 | 20.67 | 30.60 | **47.04** | 1.48x | 1.54x |

| Median TTFT (ms) | TP=1 | TP=2 | TP=4 |
|---|---:|---:|---:|
| 128 in, conc 1 | 90 | 71 | **71** |
| 128 in, conc 4 | 387 | 295 | **187** |
| 8192 in, conc 1 | 4,641 | 3,273 | **2,115** |
| 8192 in, conc 4 | 6,283 | 4,900 | **3,468** |

| Per-request decode (tok/s, 1000/TPOT) | TP=1 | TP=2 | TP=4 |
|---|---:|---:|---:|
| 128 in, conc 1 | 28.3 | 50.4 | **80.7** |
| 128 in, conc 4 | 22.5 | 41.4 | **63.3** |
| 8192 in, conc 1 | 26.6 | 46.8 | **72.7** |
| 8192 in, conc 4 | 6.9 | 10.8 | **17.2** |

Every request completed at every point: 8/8 at concurrency 1 and 16/16 at concurrency 4, for all
three TP values. No failures, no timeouts, no Triton fallback warnings.

KV capacity: `TP=1 46,400 tokens (2.83x @16K)`; `TP=4 847,232 tokens (51.71x @16K)`. At TP=1 the
model's 21 GB of weights leave very little cache — the 8K/concurrency-4 point still completed, but it
is close to the memory ceiling and longer contexts would not fit on one card.

- **Served PPL parity (`tools/served_ppl_check.py`), if run:** `not tested` — the tool requires
  `corpus.pt` and a v2 GPTQ KL JSON that are not present in this repository

## 4. What Worked, What Broke, & Notes

**TP=4 scales close to linearly for this model, in direct contradiction to the first report.** Same
host, same flags, same image, same plugin commit — only the model differs:

| TP=4 throughput vs TP=1 | Qwen3.8-27B (dense) | Nanbeige4.3-33B (dense) |
|---|---:|---:|
| 128 in, conc 1 | 0.31x | **2.78x** |
| 128 in, conc 4 | 0.51x | **2.74x** |
| 8192 in, conc 1 | 0.53x | **2.44x** |
| 8192 in, conc 4 | 1.18x | **2.28x** |
| best per-request decode at TP=4 | 9.6 tok/s | **80.7 tok/s** |

**The practical lesson is that TP scaling cannot be inferred from "dense vs MoE".** Both these models
are dense INT4-G16 GPTQ checkpoints, and they behave in opposite directions on the same hardware.
Anyone choosing a TP size on this stack has to measure the model they intend to serve.

**Hypothesis for the difference, explicitly not measured:** `Qwen3.8-27B` appears to contain
linear-attention / gated-delta-net style layers — vLLM's own compilation config for it lists
`qwen_gdn_attention_core`, `linear_attention`, `mamba_mixer2` and `short_conv` splitting ops, which
are absent for a plain `LlamaForCausalLM`. Sequential/recurrent layers cannot be tensor-sharded the
way attention and MLP weights can, so they would add per-layer cross-rank work that grows with rank
count. That would explain a decode collapse at TP=4 for Qwen and clean scaling for Llama-style
models. Testing it would mean comparing a plain-attention Qwen variant or profiling per-layer
collective time.

**Also worth noting for 4x owners:** at TP=1 this 33B model has only 46,400 tokens of KV cache, so
one card is viable for short contexts only. TP=4 raises that to 847,232 tokens, which is the real
reason to use all four cards for a model this size, independent of throughput.

**Not tested:** 32K depth, longer output lengths, prefix caching, PPL parity, and any
non-Llama dense architecture beyond the Qwen model in the companion report.
