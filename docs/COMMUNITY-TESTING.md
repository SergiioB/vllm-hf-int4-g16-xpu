# Community Hardware Testing Guide (Arc Pro B50 / B60 / B65 / B70 & Multi-GPU)

All official measurements in this repository were run on **one host with 2× Intel Arc Pro B70 (`BMG-G31`)**. That leaves huge, high-impact hardware configurations untested:

- **Arc Pro B60 (24 GB, `BMG-G21`)** — single card & multi-card (`Gemma-4-26B-A4B-it` ~15 GB weights and `Qwen3.8-27B` fit on 1× 24 GB!)
- **Arc Pro B65 (32 GB, `BMG-G31`)** — **PASS** on `v0.5.1` (`1072/1072` pytest, Gemma-4 `79.4 / 69.7 / 59.1 tok/s` @ `0/8K/32K` with `turboquant_k8v4`, using shipped `bmg_g31` binaries directly)
- **Arc Pro B50 (16 GB, `BMG-G21`)** & consumer **Arc B580 / B570** — target compact **`XeBit4`** checkpoints such as `Qwen3.5-9B-XeBit4` (`~8.5 GiB` disk / `7.2 GiB` text-only VRAM) or `Qwen3.5-4B-XeBit4` (see [`docs/XEBIT-FORMAT.md`](XEBIT-FORMAT.md) and [#19](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/issues/19); `Gemma-4-E4B` is refused by the quantizer due to per-layer embeddings / KV-shared layers)
- **4× / 8× Arc Pro B70 (`BMG-G31`)** — dense `TP=4/8`, MoE `EP=4/8`, high-concurrency batching, and large models
- **Independent 1× B70 reproductions** — confirming stranger reproducibility on different hosts, kernels, and Linux distributions

*(Platform note: **Linux with the `xe` driver (`/dev/dri`) is required**. Windows / WSL is not supported by the vLLM XPU container because WSL exposes `/dev/dxg`, not `/dev/dri`; see [#8](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/issues/8) for external Windows Level Zero multi-B70 host-USM notes.)*

**Negative results, OOMs, driver quirks, and partial runs are just as valuable as passes.** Open a PR into [`community-reports/`](../community-reports/README.md) on `SergiioB/vllm-hf-int4-g16-xpu` (or open a [Community Hardware Report issue](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/issues/new?template=community-hardware-report.md)) and we will review and merge it into the hardware compatibility table.

---

## Quick 10-Minute Verification Flow

### 1. Start the pinned stock vLLM XPU container

**Single-GPU (`TP=1`) or GPU pytest:**
```bash
IMG="vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7"
docker run --rm -it --device /dev/dri --ipc=host --shm-size 8g --network host   --entrypoint bash "$IMG"
```

**Multi-GPU (`TP=2 / 4 / 8`) — required Docker flags & oneCCL env vars:**
```bash
IMG="vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7"
docker run --rm -it \
  --device /dev/dri:/dev/dri \
  -v /dev/dri/by-path:/dev/dri/by-path:ro \
  --ipc=host --shm-size 8g --cap-add SYS_PTRACE --network host \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -e NEOReadDebugKeys=1 -e EnableDeferBacking=0 \
  -e CCL_SYCL_ALLREDUCE_SIMPLE_THRESHOLD=4294967296 \
  -e CCL_SYCL_REDUCE_SCATTER_SIMPLE_THRESHOLD=4294967296 \
  -e CCL_SYCL_ALLGATHERV_SIMPLE_THRESHOLD=4294967296 \
  -e CCL_SYCL_ALLTOALL_TMP_BUF=1 \
  -e CCL_KVS_IFACE=lo \
  -e FI_TCP_IFACE=lo \
  -e VLLM_HOST_IP=127.0.0.1 \
  --entrypoint bash "$IMG"
```

Why every multi-GPU flag above is required on Intel Arc (`xe` / Level Zero / oneCCL):
- **`-v /dev/dri/by-path:/dev/dri/by-path:ro`**: Docker `--device /dev/dri` omits the `/dev/dri/by-path` symlink directory. Without it, oneCCL crashes before model load with `ze_fd_manager.cpp:144 init_device_fds: opendir failed` / `onecclCommInitRank failed with code 11`.
- **`--cap-add SYS_PTRACE`**: Permits oneCCL's cross-rank `pidfd` exchange under Docker seccomp. Without it, oneCCL logs `pidfd is not supported, fallbacks to drmfd exchange mode` and `TP=4` can hang during communicator init.
- **`NEOReadDebugKeys=1` + `EnableDeferBacking=0`**: Diagnostic workaround for a `compute-runtime` `26.27.39122.11-0` bug shipped inside `vllm/vllm-openai-xpu:v0.31.0` on Linux `7.0` (`xe`) ([intel/compute-runtime#953](https://github.com/intel/compute-runtime/issues/953), [#980](https://github.com/intel/compute-runtime/issues/980)). Without it, whenever multiple GPUs are visible in the same Level Zero context, every device allocation is mirrored 1:1 into pinned host RAM via `xe_gem_prime_export` (e.g., ~100+ GiB of host RAM on 4× B70 at `--gpu-memory-utilization 0.90`). When host RAM runs out, Linux OOM-kills a worker and PyTorch surfaces a misleading `torch.OutOfMemoryError: XPU out of memory` despite `25+ GiB` free VRAM. Adding these two variables eliminates the 1:1 host-RAM mirror (`~100 GiB` host RAM remains free on a 125 GiB 4× B70 host at `0.90`, in both eager and graph/compile modes). *Caveat: Intel notes in `#953` that NEO debug keys are intended for debugging/workarounds rather than production; upgrading only the container runtime to `26.35.39758.10` fixed the deferred-free reclaim bug on Linux `7.0.0-34-generic` (allowing `0.90` to fit on 125 GiB RAM with `~18 GiB` free) but still mirrored ~1:1 into host RAM.*
- **`CCL_SYCL_*_SIMPLE_THRESHOLD=4294967296` + `CCL_SYCL_ALLTOALL_TMP_BUF=1`**: Keeps collectives on host-staged simple/tmp-buffer paths instead of peer-device `zeMemOpenIpcHandle`, which the `xe` driver rejects on non-P2P topologies. **Do NOT set `CCL_ZE_IPC_EXCHANGE`, `CCL_ATL_TRANSPORT`, `FI_PROVIDER`, or `CCL_ATL_SHM`** (those overrides can force oneCCL back onto the failing IPC path).
- **4× B70 note:** If `TP=4` still stalls on a non-P2P board where every rank sees all four cards, apply per-worker spawn-time `ZE_AFFINITY_MASK` isolation (see Cookbook [`docs/DUAL-B70-TP2.md`](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/blob/master/docs/DUAL-B70-TP2.md)) and report your exact startup logs.

### 2. Clone & install the plugin (`--no-deps`)

```bash
git clone https://github.com/SergiioB/vllm-hf-int4-g16-xpu.git
cd vllm-hf-int4-g16-xpu
pip install --no-deps --no-build-isolation -e .
```

*(If you bind-mount a host clone into the container at `/work` instead of cloning inside, run `git config --global --add safe.directory /work` before `pip install` to avoid git's `detected dubious ownership` error.)*

### 3. Rebuild native zebins ONLY if your GPU is `BMG-G21` (B50 / B60 / B580 / B570)

The shipped `.bin` files are AOT-compiled for `bmg_g31` (**Arc Pro B70 and Arc Pro B65** — both verified to run the prebuilt binaries directly without rebuilding). On any `BMG-G21` Xe2 card (B50 / B60 / B580 / B570), rebuild the native kernels in ~20 seconds with one command:

```bash
HF_INT4_G16_OCLOC_DEVICE=bmg_g21 bash hf_int4_g16_xpu/native/build_kernels.sh
```

*(Note: make sure the plugin checkout / `.torch_ext_build/` lives on an `exec`-mounted filesystem — a `noexec` scratch mount blocks loading the compiled native extension. You can also test the JIT fallback with `HF_INT4_G16_BACKEND=triton`.)*

### 4. Run the GPU test suite (fastest high-signal report!)

```bash
python3 -m pytest tests/ -q
```

Record the final summary line (e.g., `970 passed, 1 skipped in ...s`) and any failing test names.

*(Notes from community runs: leave `HF_INT4_G16_BACKEND` unset or `auto` for pytest so fallback tests pass, and allow **~24 GB** container RAM for a single-process full run — on 16 GB hosts, run individual test files or shards to avoid container OOM.)*

### 5. Optional: Live serve & speed check

**Important:** Do **not** pass `--enforce-eager` when benchmarking — eager mode disables XPU graph replay and costs ~2–3× decode throughput on vLLM XPU.

**1× B60 (24 GB), B65 (32 GB), or B70 (32 GB) — Gemma-4-26B-A4B-it MoE (`~15 GB` weights, `v0.5.0`):**
```bash
HF_INT4_G16_BACKEND=native HF_INT4_G16_MODE=auto vllm serve \
  SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ \
  --max-model-len 32768 --max-num-seqs 4 --gpu-memory-utilization 0.90 \
  --kv-cache-dtype turboquant_k8v4 --trust-remote-code \
  --enable-auto-tool-choice --tool-call-parser gemma4
```
*(Use `--kv-cache-dtype turboquant_k8v4` on `v0.5.0` for best depth speed & prefill, or `--kv-cache-dtype auto` for maximum KV token count — never `fp8` KV on Gemma-4, which is `2.4×` slower at 8K on vLLM XPU. On a 24 GB B60, lower `--max-model-len` to `16384` if needed.)*

**1× B70 / B65 (32 GB) — Dense models:**
- `SergiioB/Qwen3.8-27B-HF-INT4-G16-GPTQ` (`--kv-cache-dtype turboquant_k8v4` or `fp8`)
- `SergiioB/Nanbeige4.3-33B-HF-INT4-G16-GPTQ` (`--kv-cache-dtype turboquant_k8v4` or `fp8`)

**Multi-card (`TP=2 / 4 / 8` and MoE `EP=2 / 4 / 8`, `v0.5.0`):**
- Always launch the container with the **Multi-GPU Docker flags & oneCCL env vars** from Step 1 above (including `-v /dev/dri/by-path:/dev/dri/by-path:ro`, `--cap-add SYS_PTRACE`, `--shm-size 8g`, `NEOReadDebugKeys=1` + `EnableDeferBacking=0` on `v0.31.0` / Linux `7.0` `xe` to avoid host-RAM exhaustion from 1:1 peer mirroring, and `CCL_SYCL_*_SIMPLE_THRESHOLD=4294967296`).
- **4× B70 scaling is architecture-dependent** (verified in [`community-reports/`](../community-reports/README.md)):
  - **MoE (`Gemma-4-26B-A4B-it`):** pass `--enable-expert-parallel` (`EP=2/4`) — plain TP is refused because `I=704` splits to `352` (not divisible by Had64). `EP=4` cuts 8K TTFT **7.4×** and scales decode to `118 tok/s`.
  - **Pure dense (`Nanbeige4.3-33B`, Llama):** `TP=4` scales strongly (`2.78×` c1, `2.74×` c4, `847K` KV tokens).
  - **Hybrid GDN (`Qwen3.8-27B`):** `TP=2` scales cleanly (`1.65×`). On `v0.5.0`/`v0.5.1`, `TP=4` regressed in decode (leading cause under investigation in [#17](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/issues/17): `gdn.in_proj_ba` splits to `N=24` per rank, hitting Triton fallback 48×/token); **`v0.5.2` pads narrow/non-16-aligned output shards to `max(32, ceil16(N))`** with exact-zero columns to keep them on the native path — re-verification on 4× B70 is pending.
- `v0.5.0` adds Digit-DPAS `M > 8` W4A16 prefill (fixing the `v0.4.1` `RowParallelLinear` Triton fallback slowdown). Clear `VLLM_CACHE_ROOT` once when upgrading from `v0.4.x`.

---

## How to Submit Your Findings (PR or Issue)

Repository slug (watch for spaces/line-wraps if copying from social posts):
`SergiioB/vllm-hf-int4-g16-xpu`

### Option A — Pull Request (Preferred)
1. Fork and clone `https://github.com/SergiioB/vllm-hf-int4-g16-xpu.git`.
2. Copy [`community-reports/TEMPLATE.md`](../community-reports/TEMPLATE.md) to:
   ```text
   community-reports/YYYY-MM-DD-<gpu-slug>-<your-github-handle>.md
   ```
   Example: `community-reports/2026-12-02-1xb60-alice.md` or `community-reports/2026-12-03-4xb70-bob.md`.
3. Fill in the short structured fields (hardware, kernel/driver, plugin commit, commands, pytest result, serving/speed numbers, issues encountered).
4. Strip any private hostnames, local IPs, or personal directory paths.
5. Open a PR against `SergiioB/vllm-hf-int4-g16-xpu` — we will review it, link it in [`community-reports/README.md`](../community-reports/README.md), and fold verified hardware findings into the next release!

### Option B — One-Click GitHub Issue (No Git Required)
Open a [Community Hardware Report](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/issues/new?template=community-hardware-report.md) and paste your output directly.

---

## Reporting Rules (Keeping the Data Honest)

1. **No speed number without its shape:** Always include GPU model & count, power cap (if set), image digest/tag, plugin commit, model repo & revision, KV dtype, context depth, concurrency, and cold vs warm prefix cache.
2. **Report failures verbatim:** Crashes, `zeModuleCreate` errors, OOM limits, or slowdowns are gold — paste the exact traceback or log tail.
3. **Never paste secrets or private host paths:** Sanitize `/home/<user>/...`, private IPs, and tokens before committing.
