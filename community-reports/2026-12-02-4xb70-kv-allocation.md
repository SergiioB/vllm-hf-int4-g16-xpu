# 4× Arc Pro B70: serving status and large KV-cache allocation failure

**Status: KV-cache allocation failure root-caused; slow multi-GPU prefill remains separate.** On the tested host, Qwen served through 8K at TP=1, TP=2, and TP=4. TP=2 and TP=4 had very slow long-prompt prefill. Separately, TP=4 `--gpu-memory-utilization 0.90` failed during KV-cache allocation (`20.09–20.69 GiB` per rank) despite `25+ GiB` reported free VRAM. Follow-up probes isolated this to **host RAM exhaustion** from a known `intel-compute-runtime` multi-GPU mirroring bug (`26.27.39122.11-0` in the pinned container on Linux `7.0` `xe`), not a B70 single-allocation VRAM limit.

This note follows the [original merged report (#2)](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/pull/2) and its [follow-up observations](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/pull/2#issuecomment-7360474101). See the [hardware report](2026-12-02-4xb70-mgaruccio.md#5-follow-up-tp4-through-8k) for the exact serving and request commands. These are development smoke tests, not a scaling benchmark or a production configuration recommendation.

## Current state

The tests used four 32 GB Arc Pro B70s on Ubuntu 26.04.1 LTS (`7.0.0-34-generic`, `xe`) with 125 GiB host RAM and 0 swap. The host Intel Level Zero GPU package was `26.22.38646.7-1~26.04~ppa1` and the loader was `1.28.6`. The stock container shipped `libze-intel-gpu1` `26.27.39122.11-0`, Level Zero loader `1.32.0`, XPU driver `1.15.39122+11`, PyTorch `2.14.0+xpu` and Triton `3.8.0`. The image was `vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7`; plugin `a10410267b1ecf008fafffe98bcd05216fa6cb1d` (0.4.1) used the shipped G31 kernels. Model: `SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ` at `6f9d85979264f248c360957e17994a20ca4ce5dd`. The existing inference server was stopped during the tests and back to healthy afterward.

- **GPU tests:** `970 passed, 1 skipped, 45 warnings in 440.18s (0:07:20)`. All four GPUs were visible; pytest did not validate four-way tensor parallelism.
- **TP=1:** completed the 128-token and 8K workloads at concurrency 1 and 4 using FP8 KV and default graph/compile behavior.
- **TP=2:** with the updated Docker/oneCCL flags, eager execution, a fixed 2 GiB KV cache per rank and a 1,024-token prefill batch cap, the 1K and 8K single requests completed. TTFT was 105.5 s at 1K and 822.4 s at 8K; the earlier 550 s deadline was insufficient for this setup. Standalone two-rank collectives passed at the tested sizes, and per-worker GPU isolation did not make the 8K request finish within 550 s. Neither result identifies the cause of the slow serving prefill. A same-process warm repeat at 8K with the longer deadline was not run for TP=2.
- **TP=4:** eager execution with the same batch cap served through 8K, first with the 2 GiB diagnostic cache, then with startup auto-sizing at `--gpu-memory-utilization 0.60`. The fixed-cache warm test measured 160.8 s from server launch to ready. TTFT for the 128-token first/warm pair was 9.19/5.54 s; at 8K it was 360.95/360.91 s. The auto-sized run had 360.7 s TTFT at 8K. Those long requests were concurrency 1, eight output tokens and prefix caching off. Startup warmup and increased cache capacity did not materially improve that 8K latency.
- **TP=4 at `0.90`:** confirmed to fail identically in both default graph/compile and eager modes on the stock container due to host-RAM exhaustion from multi-GPU `compute-runtime` mirroring, and confirmed to boot cleanly (~20.04–20.76 GiB KV/rank) and serve completions once the mirroring/reclaim issue is mitigated.

## Observed allocation failure

The [multi-GPU launch settings in `1692710`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/commit/16927100e8cc6235e7b799c759f853008a3a450b) got TP=4 past the original oneCCL initialization problem. All four ranks loaded their model weights before the OOM. The exception came from `vllm/v1/worker/utils.py:427` in `allocate_kv_cache`, at `torch.zeros(buf_size, dtype=torch.int8, device=device)`. Selected runtime lines are reproduced below, with process/time prefixes omitted:

```text
Available KV cache memory: 20.1 GiB
torch.OutOfMemoryError: XPU out of memory. Tried to allocate 20.09 GiB. GPU 2 has a total capacity of 31.89 GiB of which 25.36 GiB is free. Of the allocated memory 4.63 GiB is allocated by PyTorch, and 12.36 MiB is reserved by PyTorch but unallocated. Please use `empty_cache` to release all unoccupied cached memory.
```

In [vLLM 0.31.0](https://docs.vllm.ai/en/v0.31.0/configuration/engine_args/#cacheconfig), `--gpu-memory-utilization` is an executor memory target, not a KV-cache percentage. Without `--kv-cache-memory-bytes`, vLLM profiles and sizes the cache at startup and allocates a single backing `int8` buffer per rank; it does not grow this allocation on demand. At the same `0.90` target, sharding model weights across four GPUs left much more of each rank's budget available for cache (`20.1–20.7 GiB`) than TP=1 did (`6.44 GiB`).

## Root cause (confirmed)

The failure is **host system RAM exhaustion** caused by a multi-GPU peer-mirroring regression in `intel-compute-runtime` `26.27.39122.11-0` (shipped inside `vllm/vllm-openai-xpu:v0.31.0`) on Linux `7.0` (`xe`), tracked upstream as [intel/compute-runtime#953](https://github.com/intel/compute-runtime/issues/953) (`GSD-13038`) and [intel/compute-runtime#980](https://github.com/intel/compute-runtime/issues/980) (`GSD-13333`):

1. **No single-allocation VRAM ceiling:** `zeDeviceGetProperties` inside the container reports `maxMemAllocSize = 32,530,182,144` bytes (**30.30 GiB**) on all four GPUs. A standalone `torch.zeros(20.09 GiB, dtype=torch.int8, device="xpu:0")` allocation succeeds on idle hardware.
2. **1:1 physical host-RAM mirror under multi-GPU visibility:** When more than one GPU is visible in the Level Zero / SYCL context (`ZE_AFFINITY_MASK=0,1,2,3`), Battlemage's `EnableDeferBacking` path exports device USM allocations via `dma-buf` (`xe_gem_prime_export` → `xe_ttm_tt_populate`) and eagerly pins a **1:1 host-RAM GTT mirror** of every device allocation (~20.3 GiB of host `MemAvailable` and ~161 MiB of `VmallocUsed` per 20 GiB GPU tensor, slowing allocation from `0.18 s` to `2.21 s`).
3. **Why `0.90` OOMed on a 125 GiB host while `0.60` passed:** On TP=4 with 0 swap, mirrored weights/activations/oneCCL buffers already reduced host `MemAvailable` to `76.6–82.7 GiB` before KV-cache allocation. All four ranks then simultaneously allocated `20.1–20.7 GiB` each (`80.4–82.8 GiB` total mirrored host RAM), exhausting host RAM and triggering `xe_gem_prime_export` failures and the Linux OOM killer (`oom-kill: ... task=VLLM::Worker_TP`). Because PyTorch's `XPUCachingAllocator` formats any `sycl::aligned_alloc_device` failure as `torch.OutOfMemoryError: XPU out of memory` with the device's free VRAM (`25.36–25.72 GiB`), the error hid the host-RAM exhaustion. At `0.60` (`11.62 GiB` KV/rank), the `46.5 GiB` mirrored KV cache fit inside the remaining host RAM.
4. **Secondary deferred-free reclaim bug in `26.27`:** With `ZE_AFFINITY_MASK=0,1,2,3` on `26.27.39122.11-0`, freeing a kernel-touched 16–20 GiB tensor (`del t; torch.xpu.empty_cache()`) could fail to release the VRAM and host-RAM mirror immediately, causing a subsequent 16.1 GiB allocation to fail with OOM despite `0 bytes allocated/reserved by PyTorch`. Upgrading only the container's `intel-compute-runtime` to `26.35.39758.10` fixed this reclaim bug (allowing 4× B70 `0.90` to fit on a 125 GiB host with `18.2 GiB` `MemAvailable` left), **but did not remove the 1:1 host-RAM mirror** on Linux `7.0.0-34-generic`.

### Standalone 20 GiB probe (`torch.zeros(20 GiB, int8, xpu:0)`)

| Runtime & env | `ZE_AFFINITY_MASK` | Alloc time | Host `Δ MemAvailable` | Host `Δ Committed_AS` | `16→free→16.1 GiB` |
|---|---|---:|---:|---:|---|
| Stock `26.27.39122.11-0` | `0` (1 GPU) | `0.181 s` | `-150 MiB` | `+21,135 MiB` | Pass |
| Stock `26.27.39122.11-0` | `0,1,2,3` (4 GPUs) | `2.209 s` | `-20,747 MiB` | `+21,717 MiB` | Fail (OOM) |
| Stock `26.27` + `NEOReadDebugKeys=1 EnableDeferBacking=0` | `0,1,2,3` (4 GPUs) | `0.221 s` | `-233 MiB` | `+228 MiB` | Pass |
| Stock `26.27` + `NEOReadDebugKeys=1 ForceZeDeviceCanAccessPerReturnValue=0` | `0,1,2,3` (4 GPUs) | `0.187 s` | `-146 MiB` | `+21,873 MiB` | Pass |
| Derived `26.35.39758.10` (`igc 2.41.5`), no debug keys | `0,1,2,3` (4 GPUs) | `2.228 s` | `-20,746 MiB` | `+20,725 MiB` | Pass |

### TP=4 vLLM startup A/B (`--gpu-memory-utilization 0.90`, `max-num-batched-tokens 1024`, FP8 KV)

All runs used the same model, plugin commit (`a1041026`), and oneCCL settings on the 125 GiB host (0 swap); successful arms verified `/health` and a 16-token `/v1/completions` request:

| Configuration | Runtime / flags | KV budget / rank | Pre-KV host `MemAvailable` | Min host `MemAvailable` | Startup & smoke result |
|---|---|---:|---:|---:|---|
| TP=1, graph/compile, `0.90` | Stock `26.27` | 6.44 GiB | — | — | Ready (8K workloads passed) |
| TP=4, eager, `0.60` | Stock `26.27` | 11.62 GiB | — | — | Ready (single requests through 8K passed) |
| TP=4, graph/compile, `0.90` | Stock `26.27` (control) | 20.1 GiB | 82.7 GiB | **0.8 GiB** | Failed: host RAM exhausted; `xe` CAT/engine resets (earlier run threw `OutOfMemoryError` on `20.09 GiB`) |
| TP=4, eager, `0.90` | Stock `26.27` (control) | 20.71 GiB | 76.6 GiB | **5.9 GiB** | Failed: `OutOfMemoryError` on `20.69 GiB` (`25.72 GiB` VRAM free) + kernel `xe_gem_prime_export` OOM-kill of `VLLM::Worker_TP` |
| TP=4, eager, `0.90` | Stock `26.27` + `NEOReadDebugKeys=1 EnableDeferBacking=0` | **20.7 GiB** (`1.98M` tok) | 104.3 GiB | **101.5 GiB** (`-468 MiB` at KV alloc) | **Ready in 159 s**; completion passed |
| TP=4, graph/compile, `0.90` | Stock `26.27` + `NEOReadDebugKeys=1 EnableDeferBacking=0` | **20.04 GiB** (`1.92M` tok) | — | **99.7 GiB** | **Ready in 209 s**; completion passed |
| TP=4, graph/compile, `0.90` | Derived `26.35.39758.10`, no debug keys | **20.26 GiB** (`1.94M` tok) | — | **18.2 GiB** (still mirrors ~102 GiB) | **Ready in 213 s**; completion passed |
| TP=4, eager, `0.90` | Derived `26.35.39758.10`, no debug keys | **20.76 GiB** (`1.99M` tok) | — | **19.2 GiB** (still mirrors ~101 GiB) | **Ready in 155 s**; completion passed |

## Workaround & caveats

- **Immediate diagnostic workaround on the pinned `v0.31.0` image:** add `-e NEOReadDebugKeys=1 -e EnableDeferBacking=0` to the multi-GPU `docker run` command. It restores pre-`26.09` backing behavior without disabling P2P or inflating `Committed_AS`, eliminating ~80+ GiB of mirrored host RAM across four B70s and unblocking `--gpu-memory-utilization 0.90` in both eager and graph/compile modes. **Caveat:** Intel explicitly noted in [intel/compute-runtime#953](https://github.com/intel/compute-runtime/issues/953) that `NEOReadDebugKeys` overrides are intended for debugging rather than production.
- **Container runtime upgrade (`26.35.39758.10`) is only a partial fix on Linux `7.0.0-34-generic`:** it fixes the deferred-free reclaim bug so 4× B70 `0.90` fits on a 125 GiB host without debug keys, but it still pins a ~1:1 host-RAM mirror (`~18–19 GiB` remaining on 125 GiB RAM) and will still exhaust RAM on smaller-memory hosts or denser multi-GPU setups until a combined runtime/kernel fix lands (upstream reports in `#953`/`#980` note different behavior on Linux `6.17` and `7.2`).
- **Separate issue:** The startup allocation failure is completely separate from the slow multi-GPU long-prompt prefill (`361 s` at 8K on TP=4, `822 s` at 8K on TP=2 in `v0.4.1`).

## Remaining open items

1. Measure a warm 8K TP=2 repeat with the extended deadline and profile multi-GPU prefill separately (including re-testing on `v0.5.0` once native `M > 8` W4A16/Digit-DPAS kernels land). Do not infer a scaling factor from the current single-request diagnostics.
2. Re-test `compute-runtime` `26.44+` and newer `xe` kernels (`7.2+`) on 4× B70 to confirm when the 1:1 host-RAM mirror disappears without `NEOReadDebugKeys=1 EnableDeferBacking=0`.
