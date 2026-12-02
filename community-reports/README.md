# Community Hardware Test Reports

Independent hardware verification reports submitted by community members running `vllm-hf-int4-g16-xpu` across Intel Arc Xe2 GPUs (`B50`, `B60`, `B65`, `B70`, `B580`, and multi-GPU rigs).

Want to contribute your results (passes, partial runs, or failures)? Follow [`docs/COMMUNITY-TESTING.md`](../docs/COMMUNITY-TESTING.md), copy [`TEMPLATE.md`](TEMPLATE.md), and open a PR!

## Verified Reports Index

| Date | Hardware | `ocloc` Target | Plugin Commit | GPU Pytest | Model / Serving Summary | Verdict | Report |
|---|---|---|---|---|---|---|---|
| 2026-12-01 | 1× Intel Arc Pro B70 (32 GB, 230 W) | `bmg_g31` | `v0.4.1` (`f24153d`) | `970 passed, 1 skipped` | Gemma-4-26B-A4B-it (`86.0 / 58.2 / 40.5 tok/s` @ `0/8K/32K`, `auto` KV, PPL parity PASS, `20/26` vs `17/26` RTN) | Baseline reference | [Technical Report](../docs/TECHNICAL-REPORT.md) |
| *Pending* | *1× / 2× Arc Pro B60 (24 GB)* | *`bmg_g21`* | — | *Seeking tester* | *Gemma-4-26B-A4B-it / Qwen3.8-27B* | *Open call* | [Submit PR](TEMPLATE.md) |
| *Pending* | *1× Arc Pro B50 / B65 (16 GB+)* | *`bmg_g21`* | — | *Seeking tester* | *8B–14B dense / small MoE* | *Open call* | [Submit PR](TEMPLATE.md) |
| 2026-12-02 | 4× Intel Arc Pro B70 (32 GB, @mgaruccio) | `bmg_g31` | `v0.4.1` (`a104102`) | `970 passed, 1 skipped` | Qwen3.8-27B TP=1 PASS (`31.4 / 29.9 tok/s` @ 128/8K, `91.1 tok/s` agg C=4); TP=2 128 PASS (`53.0 tok/s`) then 8K timeout on Triton fallback; TP=4 stalled without `SYS_PTRACE`/oneCCL env | Partial | [Report](2026-12-02-4xb70-mgaruccio.md) |
| *Pending* | *8× Arc Pro B70 / 4× TP=4 follow-up* | *`bmg_g31`* | — | *Seeking tester* | *Dense TP=4/8 & MoE EP=2/4/8* | *Open call* | [Submit PR](TEMPLATE.md) |
