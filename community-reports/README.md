# Community Hardware Test Reports

Independent hardware verification reports submitted by community members running `vllm-hf-int4-g16-xpu` across Intel Arc Xe2 GPUs (`B50`, `B60`, `B65`, `B70`, `B580`, and multi-GPU rigs).

Want to contribute your results (passes, partial runs, or failures)? Follow [`docs/COMMUNITY-TESTING.md`](../docs/COMMUNITY-TESTING.md), copy [`TEMPLATE.md`](TEMPLATE.md), and open a PR!

## Verified Reports Index

| Date | Hardware | `ocloc` Target | Plugin Commit | GPU Pytest | Model / Serving Summary | Verdict | Report |
|---|---|---|---|---|---|---|---|
| 2026-12-01 | 1× Intel Arc Pro B70 (32 GB, 230 W) | `bmg_g31` | `v0.4.1` (`f24153d`) | `970 passed, 1 skipped` | Gemma-4-26B-A4B-it (`86.0 / 58.2 / 40.5 tok/s` @ `0/8K/32K`, `auto` KV, PPL parity PASS, `20/26` vs `17/26` RTN) | Baseline reference | [Technical Report](../docs/TECHNICAL-REPORT.md) |
| 2026-12-03 | 1× Intel Arc Pro B70 (32 GB, 230 W, `@themactep`) | `bmg_g31` | `v0.4.1` | `968 passed, 2 CPU-only fails, 1 skipped` | Independent Debian / kernel 7.3.6 reproduction: Gemma-4 (`85.8 / 56.7 / 40.0 tok/s`, within 3% of ref), Qwen3.8-27B BC (`31.4 / 30.3 / 27.7 tok/s`) | Pass (CPU test bug fixed) | [Report](2026-12-03-1xb70-themactep.md) |
| 2026-12-03 | 1× Intel Arc Pro B65 (32 GB, 200 W, `@tilleyjason-commits`) | `bmg_g31` | `v0.5.1` (`7356287`) | **`1072 passed, 1 skipped`** | Non-eager Gemma-4 + `turboquant_k8v4`: **`79.4 / 69.7 / 59.1 tok/s`** @ `0/8K/32K`, 32K TTFT `51.5 s`, **0 GPU resets** | **PASS** | [Report](2026-12-03-1xb65-tilleyjason-commits.md) |
| 2026-12-02 | 1× Intel Arc Pro B65 (32 GB, 200 W, `@timnevits`) | `bmg_g31` | `v0.4.1` (`f24153d`) | `968 passed, 2 CPU-only fails, 1 skipped` | Prebuilt `bmg_g31` kernels PASS; Gemma-4 ran in `--enforce-eager` (`26.2 / 19.2 tok/s` @ 100/8K, 32K timed out at 600 s + teardown reset; superseded by `v0.5.1` non-eager run above) | Partial (eager mode) | [Report](2026-12-02-1xb65-timnevits.md) |
| 2026-12-02 | 4× Intel Arc Pro B70 (32 GB, `@mgaruccio`) | `bmg_g31` | `v0.4.1` (`a104102`) | `970 passed, 1 skipped` | Qwen3.8-27B TP=1/2/4 reachability + confirmed root cause & `EnableDeferBacking=0` fix for `xe_gem_prime_export` 1:1 host-RAM OOM at `0.90` | Pass (root cause + fix) | [Report](2026-12-02-4xb70-mgaruccio.md) · [KV OOM](2026-12-02-4xb70-kv-allocation.md) |
| 2026-12-02 | 4× Intel Arc Pro B70 (32 GB, `@seth586`) | `bmg_g31` | `v0.5.0` (`61ca464`) | — | Qwen3.8-27B (hybrid GDN) TP=1/2/4 sweep: TP=2 scales (`30.9 → 51.1 tok/s`, 1.65×; Digit-DPAS 128-tok TTFT `5,540 → 100 ms`), TP=4 regresses in decode (`9.6 tok/s`) | Pass (scaling measured) | [Report](2026-12-02-4xb70-tp4-scaling-seth586.md) |
| 2026-12-03 | 4× Intel Arc Pro B70 (32 GB, `@seth586`) | `bmg_g31` | `v0.5.0` (`61ca464`) | — | Gemma-4-26B-A4B-it MoE `EP=2/4`: plain TP refused (`not divisible by Had64`); EP=4 cuts 8K TTFT **7.4×** (`12.1 → 1.63 s`), decode `91 → 118 tok/s`, 8K c4 **5.68×** | Pass (EP=4 scales) | [Report](2026-12-03-4xb70-moe-ep-seth586.md) |
| 2026-12-03 | 4× Intel Arc Pro B70 (32 GB, `@seth586`) | `bmg_g31` | `v0.5.0` (`61ca464`) | — | Nanbeige4.3-33B (dense Llama) TP=1/2/4: **TP=4 scales strongly** (`28.0 → 49.4 → 77.8 tok/s` c1, **2.78×**; `232.6 tok/s` c4; KV `46K → 847K` tokens) | Pass (TP=4 scales) | [Report](2026-12-03-4xb70-nanbeige33b-scaling-seth586.md) |
| 2026-12-03 | 2× Intel Arc Pro B60 (24 GB, `@maxious`) | `bmg_g21` | `v0.5.0` (`9200c45`) | `984 passed, 88 venv-drift fails` ([#21](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/issues/21)) | `71/71` `bmg_g21` kernels 0 spills; Qwen3.8-27B **TP=2 8K/c4 PASS `16/16`** (`113.1 tok/s` agg @ 128, `1,636 tok/s` prefill @ 8K, 0 Triton fallback); TP=1 OOM on 24 GiB | Partial (TP=2 PASS) | [Report](2026-12-03-b60-2x-maxious.md) |
| *Pending* | *1× Arc Pro B60 (24 GB)* | *`bmg_g21`* | — | *Seeking tester* | *Gemma-4-26B-A4B-it (TP=1)* | *Open call* | [Submit PR](TEMPLATE.md) |
| *Pending* | *1× Arc Pro B50 (16 GB) / B580 (12 GB)* | *`bmg_g21`* | — | *PR #15 in review* | *8B–14B dense / small MoE* | *Open call* | [Submit PR](TEMPLATE.md) |
| *Pending* | *8× Arc Pro B70* | *`bmg_g31`* | — | *Seeking tester* | *Dense TP=8 & MoE EP=8* | *Open call* | [Submit PR](TEMPLATE.md) |
