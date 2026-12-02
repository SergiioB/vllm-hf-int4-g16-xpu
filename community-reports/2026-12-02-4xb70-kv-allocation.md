# 4× Arc Pro B70: serving status and large KV-cache allocation failure

**Status: investigation in progress.** On the tested host, Qwen served through 8K at TP=1, TP=2, and TP=4. TP=2 and TP=4 had very slow long-prompt prefill. Separately, one TP=4 startup failed on a single 20.09 GiB KV-buffer allocation. A lower startup budget worked; the allocation failure's root cause and the highest safe budget are unknown.

This note follows the [original merged report (#2)](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/pull/2) and its [follow-up observations](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/pull/2#issuecomment-7360474101). See the [hardware report](2026-12-02-4xb70-mgaruccio.md#5-follow-up-tp4-through-8k) for the exact serving and request commands. These are development smoke tests, not a scaling benchmark or a production configuration recommendation.

## Current state

The tests used four 32 GB Arc Pro B70s on Ubuntu 26.04.1 LTS (`7.0.0-34-generic`, `xe`). The host Intel Level Zero GPU package was `26.22.38646.7-1~26.04~ppa1` and the loader was `1.28.6`. The stock container reported XPU driver `1.15.39122+11`, PyTorch `2.14.0+xpu` and Triton `3.8.0`. The image was `vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7`; plugin `a10410267b1ecf008fafffe98bcd05216fa6cb1d` (0.4.1) used the shipped G31 kernels. Model: `SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ` at `6f9d85979264f248c360957e17994a20ca4ce5dd`. The existing inference server was stopped during the tests and back to healthy afterward.

- **GPU tests:** `970 passed, 1 skipped, 45 warnings in 440.18s (0:07:20)`. All four GPUs were visible; pytest did not validate four-way tensor parallelism.
- **TP=1:** completed the 128-token and 8K workloads at concurrency 1 and 4 using FP8 KV and default graph/compile behavior.
- **TP=2:** with the updated Docker/oneCCL flags, eager execution, a fixed 2 GiB KV cache per rank and a 1,024-token prefill batch cap, the 1K and 8K single requests completed. TTFT was 105.5 s at 1K and 822.4 s at 8K; the earlier 550 s deadline was insufficient for this setup. Standalone two-rank collectives passed at the tested sizes, and per-worker GPU isolation did not make the 8K request finish within 550 s. Neither result identifies the cause of the slow serving prefill. A same-process warm repeat at 8K with the longer deadline was not run for TP=2.
- **TP=4:** eager execution with the same batch cap served through 8K, first with the 2 GiB diagnostic cache, then with startup auto-sizing at `--gpu-memory-utilization 0.60`. The fixed-cache warm test measured 160.8 s from server launch to ready. TTFT for the 128-token first/warm pair was 9.19/5.54 s; at 8K it was 360.95/360.91 s. The auto-sized run had 360.7 s TTFT at 8K. Those long requests were concurrency 1, eight output tokens and prefix caching off. Startup warmup and increased cache capacity did not materially improve that 8K latency.

## Observed allocation failure

The [multi-GPU launch settings in `1692710`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/commit/16927100e8cc6235e7b799c759f853008a3a450b) got TP=4 past the original oneCCL initialization problem. All four ranks loaded their model weights before the OOM. The exception came from `vllm/v1/worker/utils.py:427` in `allocate_kv_cache`, at `torch.zeros(buf_size, dtype=torch.int8, device=device)`. Selected runtime lines are reproduced below, with process/time prefixes omitted:

```text
Available KV cache memory: 20.1 GiB
torch.OutOfMemoryError: XPU out of memory. Tried to allocate 20.09 GiB. GPU 2 has a total capacity of 31.89 GiB of which 25.36 GiB is free. Of the allocated memory 4.63 GiB is allocated by PyTorch, and 12.36 MiB is reserved by PyTorch but unallocated. Please use `empty_cache` to release all unoccupied cached memory.
```

| Configuration | Weight load per rank | KV cache budget per rank | Observed startup result |
|---|---:|---:|---|
| TP=1, graph/compile default, `0.90` auto | 17.94 GiB | 6.44 GiB | Ready |
| TP=4, graph/compile default, `0.90` auto | 4.62 GiB | 20.1 GiB | OOM on 20.09 GiB tensor |
| TP=4, graph/compile default, fixed bytes | 4.62 GiB | 2 GiB | Ready; short requests passed |
| TP=4, eager, `0.60` auto | 4.62 GiB | 11.62 GiB | Ready; requests through 8K passed |

In [vLLM 0.31.0](https://docs.vllm.ai/en/v0.31.0/configuration/engine_args/#cacheconfig), `--gpu-memory-utilization` is an executor memory target, not a KV-cache percentage. Without `--kv-cache-memory-bytes`, vLLM profiles and sizes the cache at startup; it does not grow this allocation on demand. At the same `0.90` target, sharding model weights across four GPUs left much more of each rank's budget available for cache than TP=1 did. The 2 GiB setting was a diagnostic workaround; `0.60` was a conservative auto-sizing point, not a tuned limit.

## Hypotheses, not findings

- The error reports more free memory than the failing request, so this is not explained by the reported aggregate free VRAM alone. One hypothesis is a single-allocation limit or policy in the PyTorch XPU / Unified Runtime / Level Zero path. The error does not expose the underlying runtime status or its allocation limit. It also does not establish a need for physically contiguous VRAM.
- Allocation layout, profiling accounting, runtime reservations, or differences between workers could also matter. Graph capture was enabled in the failing run but not in the `0.60` auto-sizing run. The latter changed two settings, so it cannot isolate graph capture or utilization.
- The startup allocation failure and the slow prefill after successful startup should be tracked separately. The Triton fallback for TP row-parallel W4A16 at `M > 8` was logged, but the current data do not identify the prefill bottleneck.

## Untested / next checks

1. On the verified TP=4 eager recipe, leave the byte cap unset and retry `0.90`, changing only the utilization target from `0.60`. Record cache bytes and per-rank memory at startup, and whether `/health` becomes ready; if it does, verify a completion through the API. If it fails, bracket with intermediate utilization settings on fresh starts. No eager `0.90` result or intermediate point exists yet.
2. If the same allocation fails, use the pinned stack and otherwise idle GPUs to check the device-reported maximum allocation size and compare a single initialized buffer against an equal total split across smaller buffers. Run those probes in separate fresh processes and record the runtime error, not just aggregate free memory. A standalone pass would point back toward vLLM's startup context rather than prove a universal allocation ceiling.
3. Measure a warm 8K TP=2 repeat with the extended deadline and profile the multi-GPU prefill separately. Do not infer a scaling factor from the current single-request diagnostics.
