# Track A decode SOL optimization · 2026-12-04

On one RTX 5080, the final T=8 stack reduced a 4,096-token fixed-proposal round from **10.579 to 10.039 ms** and a merged round from **11.839 to 11.227 ms**. The fixed graph removed 360 kernels. The short merged graph removed 369. The same build serves the segmented EXL3 3.3 bpw target, block-128 FP8 DFlash 2 drafter and shared FP8 unembed, BF16 sliding windows and NVFP4 Full KV.

The search used CUDA 13.0.88, driver 580.105.08, a 65,536-position Forge arena, resident production weights, and complete CUDA graphs. Fixed-proposal timings include verify, commit and store. Merged timings also include drafting. Context lengths of 4,096 and 55,232 tile the 27-token `short_math` fixture. The HTTP suites use their original prompts.

| Frozen binary | SHA-256 |
|---|---|
| Phase 0 at `367d6ada`, `baseline-moe-attn-segmented` | `e04a1e5a806e21655432fc284d0250fc765360193d14589eeec2d8b96c3edb40` |
| Release, `wave4-best` | `16ad5e3cd28811a412a45b5af1de352ad6e22dca1c5c9cbd9acacb3c666767ba` |

## Final Forge latency

Six warmups and 108 interleaved pairs per reference and condition. The final wall is from the Phase 0 pair. The Wave 3 delta is from its own direct comparison.

| Context / mode | Phase 0 ms | Wave 3 ms | Wave 4 ms | Δ Wave 3 ms | Δ Phase 0 ms | Wave 4 launches |
|---|---:|---:|---:|---:|---:|---:|
| 27 fixed | 9.403 | 9.055 | 8.971 | -0.079 | -0.431 | 1100 |
| 4,096 fixed | 10.579 | 10.127 | 10.039 | -0.097 | -0.540 | 1099 |
| 55,232 fixed | 11.329 | 10.874 | 10.787 | -0.092 | -0.542 | 1099 |
| 27 merged | 10.597 | 10.166 | 10.087 | -0.073 | -0.510 | 1158 |
| 4,096 merged | 11.839 | 11.312 | 11.227 | -0.100 | -0.611 | 1158 |

## Changes retained

| Wave | Retained production changes | Measured effect against preceding stack |
|---|---|---|
| 1 · sparse MoE | Fuse expert accumulation, MLP SConv and residual add. Pack compensated inputs four channels per lane. Dispatch double-tile experts first, favoring 3.5-bit experts within each band. | 0.112–0.131 ms less per fixed round, 48 fewer launches. |
| 2 · target glue | Fuse dense output with attention SConv, attention combine with gated fragment preparation, and QKVG finish with QKV prep. Fork the ring write after SWA readers. Cluster residuals and pack BF16 gate partials at the producer. | 0.313–0.326 ms less per fixed round, 312 fewer launches. At 4K, 63.4 of 68.0 µs of cache writes overlapped Combine. |
| 3 · SWA and drafter | Double-buffer 16-key BF16 tiles, split PV channels across four warps, copy contiguous history and elide empty numerators. Merge 26-bit tile-local and 34-bit global selector keys. Fuse drafter normalization and ConvPre. | 0.148 ms less at 4K fixed and 0.204 ms less at 4K merged, nine fewer merged launches. |
| 4 · stall-guided changes | Reduce SWA to one block barrier per tile, finish each residual query within one CTA after the cluster barrier, and pipeline MsgGate weights through shared memory. | 0.073–0.100 ms less across the five final comparisons. |

## Numerical and release acceptance

Release rebuilt the same `forward.so` bytes as `wave4-best`. The resident Forge host compared two distinct DSOs on the same production FP8 checkpoints. Golden KLD evaluated every requested position. Agent KLD teacher-forced up to 256 greedy reference continuation positions per prompt, stopping at EOS. The aggregate covered **910 positions**, with zero nonfinite logits and **0 B** unload loss for each suite.

| Suite | Case | Positions | KL mean / p95 / max | Top-1 matches | Max absolute logit difference |
|---|---|---:|---|---:|---:|
| Golden | short_math | 75 | 0 / 0 / 0 | 75/75 | 0 |
| Golden | short_sky | 125 | 0 / 0 / 0 | 125/125 | 0 |
| Golden | short_code | 161 | 0 / 0 / 0 | 161/161 | 0 |
| Agent | django__django-11099 | 55 | 0 / 0 / 0 | 55/55 | 0 |
| Agent | pydata__xarray-4687 | 125 | 0 / 0 / 0 | 125/125 | 0 |
| Agent | pallets__flask-5014 | 113 | 0 / 0 / 0 | 113/113 | 0 |
| Agent | psf__requests-1142 | 256 | 0 / 0 / 0 | 256/256 | 0 |

- Golden KLD archive `20261204T112539.349348Z-weights-kld-e30a0965` and agent continuation KLD `20261204T112653.152878Z-weights-kld-b8eba07b`.
- The 1,024-token prefill A/B used four rounds of 12 interleaved pairs. Median latency was 157.987217 ms for Phase 0 and 157.986858 ms for the release (6,481.6 tokens/s each). Hidden state and logits matched exactly, with 0 B post-unload loss. Archive `20261204T112711.540168Z-forge-ab-54391fc0`.
- `forge ptxas` checked 100 kernel instantiations across all eight changed CUDA translation units for `sm_120a`. Every kernel recorded 0 B spill stores and loads. Archive `20261204T112721.360192Z-forge-ptxas-f7d9995e`.
- The complete seven-group GPU gate passed with `[model].weights_dir=flint-moe-attn-seg/Maxrio--Inkling-2-Mini-exl3--3.3bpw` and `draft_weights_dir=incoai--Inkling-2-Mini-DFlash2` under `/home/xzq/models`, matching the BF16 golden fixtures. Production parity and HTTP used both checkpoints under `/home/xzq/models/flint-fp8-b128/`. CTest passed 12/12, the E2E tests matched the canonical token fixtures, and runtime matched reductions across AR and DFlash 2 on 288/288 tokens. DFlash 2 reproduced 49/49 greedy tokens. The operator, E2E, runtime, Forge and drafter teardown measurements returned 0 B. Server checks passed 18 chat templates and eight tokenizer cases. Archive `20261204T113759.859389Z-dev-check-f82158ff`.
- GPU regressions compare T=8 against four-row unrounded MoE slot projections and the unfused finish/trace. They check dense Q/K/V/gate output, convolution history, boundary carry and prepared attention fragments. Separate tests exercise the residual and gate reduction paths, poisoned empty SWA split storage, selector ties across tiles and the vocabulary tail, and normalized drafter convolution against consecutive operator calls. Accepted prefixes of 0, 2, 3, 4, 7 and 8 rows exercise both sides of the SWA ring wrap. Forge RPC tests cover post-commit state, the drafter distribution, state dumps and the route histogram.
- Two development test runs exposed fixture errors. The Full-attention case initially used absent sliding-layer weights. The first skewed eight-row MoE sample overrepresented one row of the four-row golden RMS fixture (0.000321 against a 0.000300 bound). The repaired test checks the original four-row distribution against the original bound, then requires every output and unrounded slot projection in both skewed and balanced eight-row batches to equal that reference. All existing golden tolerances and input samples were preserved.
- Production FP8 also passed ops-golden, runtime-golden, forge-host and server in one invocation (`20261204T114608.173127Z-dev-check-5742fb36`). After poisoning the shared fragment buffer between reference and fused calls, ops-golden passed on both production and golden weights (`20261204T114613.908198Z-dev-check-4c431133` for the latter). Final Release build `20261204T114437.311353Z-dev-build-2d473eef`.
- The local gate passed 247 Python and 31 Rust tests, C++/CUDA, Rust and Python formatting, Clippy, Ruff and repository hygiene (`20261204T114549.461785Z-dev-check-374593b5`).

## Production HTTP benchmarks

Cold C1 requests used the production block-128 FP8 checkpoints on remote loopback, NVFP4 Full KV, 512 MiB reserve, zero prefix snapshots, CUDA graphs, T=8 verification and 1,024-token prefill chunks. Short and agent used one warmup and three measured rounds per case. Agent48 used one measured request per case and zero warmups. All three paired comparison archives have zero metadata warnings. The server auto-sized to **268,032** positions, as in each reference archive. The `/ready` record is `20261204T113804.773217Z-dev-serve-48ecd72b`.

Agent48 processed 1,325,569 prompt tokens and emitted 18,497 tokens in 3,294 decode rounds on both builds. Pooled decode time fell from 40.179 to 38.290 s. Prefill increased from 246.654 to 247.599 s, and total client request time fell from 287.937 to 287.002 s. Paired prefill throughput decreased 0.4% (95% CI −0.6% to −0.3%) despite the unchanged isolated T=1024 prefill measurement. The single length finish, `pytest-dev__pytest-10081`, reached the same 8,192-token cap in both runs.

All 69 paired requests matched their finish reasons, emitted-token counts, round counts, accepted-token counts and acceptance histograms. All 12 four-case agent outputs matched in content, reasoning, tool types, names and arguments after excluding server-generated call IDs. This Agent48 run retained all 48 outputs. Its reference archived telemetry only.

Pooled TPOT divides total server decode time by total decode rounds. Decode throughput excludes each request’s first token. Prefill throughput divides total prompt tokens by total server prefill time. Each pair shows the prefill-optimization reference followed by the Track A release. A single finish histogram applies to both runs.

| Suite / group | Requests | TPOT ms/round | Server decode tok/s | Prefill tok/s | Tokens/round | Finish reasons, reference → release |
|---|---|---|---|---|---|---|
| short | 9 | 11.20 → 10.68 | 392.5 → 411.4 | 4,997 → 4,984 | 4.40 → 4.40 | 9 length |
| agent | 12 | 12.13 → 11.55 | 393.5 → 413.1 | 5,411 → 5,392 | 4.77 → 4.77 | 12 tool_calls |
| agent48 | 48 | 12.20 → 11.62 | 459.2 → 481.8 | 5,374 → 5,354 | 5.60 → 5.60 | 1 length, 47 tool_calls |
| Q1 | 12 | 11.78 → 11.21 | 430.1 → 452.0 | 5,869 → 5,822 | 5.07 → 5.07 | 12 tool_calls |
| Q2 | 12 | 12.28 → 11.72 | 495.6 → 519.5 | 5,669 → 5,649 | 6.09 → 6.09 | 1 length, 11 tool_calls |
| Q3 | 12 | 12.05 → 11.49 | 433.3 → 454.4 | 5,504 → 5,485 | 5.22 → 5.22 | 12 tool_calls |
| Q4 | 12 | 12.51 → 11.90 | 420.2 → 441.5 | 5,106 → 5,089 | 5.26 → 5.26 | 12 tool_calls |
| explore | 16 | 12.32 → 11.75 | 494.6 → 518.5 | 5,388 → 5,367 | 6.09 → 6.09 | 1 length, 15 tool_calls |
| edit | 16 | 12.05 → 11.48 | 392.5 → 411.8 | 5,361 → 5,339 | 4.73 → 4.73 | 16 tool_calls |
| debug | 16 | 12.01 → 11.43 | 414.0 → 435.3 | 5,375 → 5,356 | 4.97 → 4.97 | 16 tool_calls |

### Paired uncertainty

Percent changes and 95% percentile intervals use geometric means of paired case-median ratios and 2,000 case resamples with seed 42, following `bench compare`. A positive throughput delta is faster. Group intervals resample cases within the named group. Pooled rates above weight by work, so their ratios can differ from the paired estimates.

| Suite / group | Case pairs | Δ TPOT % [95% CI] | Δ decode rate % [95% CI] | Δ prefill rate % [95% CI] |
|---|---|---|---|---|
| short | 3 | -4.5% [-5.0, -4.1] | +4.8% [+4.1, +5.7] | -0.1% [-0.4, +0.0] |
| agent | 4 | -4.8% [-5.0, -4.6] | +5.1% [+4.8, +5.2] | -0.4% [-0.6, -0.2] |
| agent48 | 48 | -4.8% [-4.9, -4.7] | +5.0% [+4.9, +5.1] | -0.4% [-0.6, -0.3] |
| Q1 | 12 | -4.7% [-4.7, -4.6] | +4.9% [+4.8, +5.0] | -0.7% [-1.0, -0.3] |
| Q2 | 12 | -4.6% [-4.8, -4.5] | +4.9% [+4.8, +5.0] | -0.4% [-0.4, -0.3] |
| Q3 | 12 | -4.8% [-4.9, -4.7] | +5.0% [+4.9, +5.2] | -0.3% [-0.4, -0.3] |
| Q4 | 12 | -5.0% [-5.2, -4.8] | +5.3% [+5.1, +5.5] | -0.3% [-0.4, -0.3] |
| explore | 16 | -4.6% [-4.7, -4.5] | +4.9% [+4.8, +5.0] | -0.4% [-0.7, -0.1] |
| edit | 16 | -4.8% [-4.8, -4.7] | +5.0% [+4.9, +5.1] | -0.5% [-0.7, -0.4] |
| debug | 16 | -4.9% [-5.1, -4.8] | +5.2% [+5.0, +5.4] | -0.4% [-0.5, -0.3] |

| Suite | Additional paired metric | Change % [95% CI] |
|---|---|---|
| short | client_ttft_ms | -0.5% [-0.9, +0.1] |
| short | client_e2e_ms | -3.1% [-3.2, -2.9] |
| short | prefill_ms | +0.1% [-0.0, +0.4] |
| short | tokens_per_round | +0.0% [+0.0, +0.0] |
| agent | client_ttft_ms | +0.3% [+0.2, +0.6] |
| agent | client_e2e_ms | -0.0% [-0.1, +0.2] |
| agent | prefill_ms | +0.4% [+0.2, +0.6] |
| agent | tokens_per_round | +0.0% [+0.0, +0.0] |
| agent48 | client_ttft_ms | +0.4% [+0.3, +0.5] |
| agent48 | client_e2e_ms | -0.1% [-0.4, +0.1] |
| agent48 | prefill_ms | +0.4% [+0.3, +0.6] |
| agent48 | tokens_per_round | +0.0% [+0.0, +0.0] |

### Short and agent cases

| Suite | Case | TPOT ms/round | Server decode tok/s | Prefill tok/s | Finish reasons, release |
|---|---|---|---|---|---|
| short | short_chat | 10.91 → 10.47 | 495.0 → 515.5 | 2,019 → 2,018 | 3 length |
| short | short_debug | 11.18 → 10.70 | 384.0 → 401.4 | 4,614 → 4,611 | 3 length |
| short | short_review | 11.41 → 10.82 | 331.2 → 349.4 | 5,590 → 5,570 | 3 length |
| agent | django__django-11099 | 11.70 → 11.11 | 399.6 → 420.8 | 5,964 → 5,947 | 3 tool_calls |
| agent | pydata__xarray-4687 | 12.07 → 11.49 | 506.9 → 532.4 | 5,828 → 5,807 | 3 tool_calls |
| agent | pallets__flask-5014 | 11.77 → 11.19 | 315.8 → 332.1 | 5,628 → 5,588 | 3 tool_calls |
| agent | psf__requests-1142 | 12.47 → 11.90 | 400.0 → 419.3 | 5,108 → 5,098 | 3 tool_calls |

### HTTP run ledger

| Suite | Reference tag | Reference run ID | Release tag | Release run ID | Paired comparison ID |
|---|---|---|---|---|---|
| short | @prefill-opt-short | 20261203T181120.279079Z-bench-run-e6d9c130 | @track-a-decode-short | 20261204T113811.551349Z-bench-run-ba8bc20c | 20261204T113811.649358Z-bench-compare-274165a6 |
| agent | @prefill-opt-agent | 20261203T181248.930142Z-bench-run-877ce6a9 | @track-a-decode-agent | 20261204T113940.077851Z-bench-run-09cfed45 | 20261204T113940.215118Z-bench-compare-e1e7efab |
| agent48 | @prefill-opt-agent48 | 20261203T181759.693279Z-bench-run-4e98dbef | @track-a-decode-agent48 | 20261204T114428.647172Z-bench-run-358daab9 | 20261204T114428.809058Z-bench-compare-bfafab52 |

Canary passed all six cases (`@track-a-decode-canary`, `20261204T113807.579282Z-bench-run-99c95410`). The temperature-1.0 streaming smoke with seed 5080 finished all three short requests at their length caps, totaling 192 output tokens, 11.67 ms/round and 415.3 server decode tok/s. It ran at 11:44:28 UTC with `--no-archive`. The clean server stop is recorded in `20261204T114431.068399Z-dev-serve-1b593970`.

## Counter measurements

Performance counters were enabled (`RmProfilingAdminOnly=0`). Nsight Compute 2025.3.1 captured the first matching graph node per launch configuration inside the profiler range of a restored, fixed-proposal 4,096-token `short_math` verify. The temporary Forge host held the GPU lease. NCU used kernel replay (14 passes), node-level graph profiling, no cache flush and no clock lock. Counters describe those isolated launches. Separate Nsight Systems captures measure full-graph latency and overlap. The profiler reported a 140 MiB free-memory decrease in the disposable NCU process, which exited before the regular resident timing tests. Saved counter exports reside under `.runs/20261204-wave4-baseline-ncu-4k.csv` and `.runs/20261204-wave4-final-ncu-4k.csv`.

| Kernel / configuration | NCU µs | DRAM % peak | Active occupancy % | Issue % | Eligible warps/scheduler | Top warp stalls, % | Shared load bank conflicts |
|---|---:|---:|---:|---:|---:|---|---:|
| DensePrepare<2304, 0> (36, 4, 1) | 3.55 | 61.9 | 12.3 | 27.3 | 0.35 | short scoreboard 32.4, long scoreboard 24.6, wait 13.8 | 0 |
| DenseMma<2304, 2, 3> (128, 3, 1) | 18.27 | 82.0 | 35.8 | 33.8 | 0.44 | long scoreboard 71.4, wait 8.1, math pipe throttle 5.1 | 0 |
| DenseFinishQkv (64, 1, 1) | 6.37 | 41.4 | 16.2 | 17.9 | 0.20 | long scoreboard 44.3, short scoreboard 24.3, wait 13.9 | 1,152 |
| WrDuSinkSplit (26, 9, 1) | 5.34 | 38.4 | 22.2 | 18.8 | 0.25 | long scoreboard 61.6, wait 12.8, short scoreboard 5.7 | 168 |
| RelClipLogits (16, 8, 1) | 4.26 | 1.5 | 25.1 | 22.4 | 0.28 | long scoreboard 25.1, barrier 22.1, short scoreboard 16.1 | 20,480 |
| SwaDecodeMma<0> (8, 1, 16) | 15.46 | 31.5 | 12.6 | 19.4 | 0.22 | long scoreboard 24.9, wait 23.2, short scoreboard 16.3 | 0 |
| BlockResidualCluster (8, 8, 1) | 6.78 | 0.6 | 7.5 | 4.2 | 0.04 | barrier 51.6, long scoreboard 17.4, wait 8.7 | 0 |
| MsgGateDownSplit (4, 15, 3) | 5.41 | 35.0 | 16.9 | 17.2 | 0.19 | long scoreboard 49.1, wait 17.5, barrier 12.2 | 0 |
| MsgGateUpMix (36, 3, 1) | 5.73 | 33.2 | 21.8 | 20.4 | 0.28 | long scoreboard 47.8, short scoreboard 15.6, wait 12.0 | 48,384 |
| MsgGateApplyNormSplit (9, 8, 3) | 2.82 | 0.3 | 10.1 | 7.7 | 0.08 | long scoreboard 56.8, short scoreboard 23.1, wait 8.6 | 0 |
| MsgGateDownSplit (4, 15, 1) | 4.29 | 15.0 | 8.3 | 9.3 | 0.09 | long scoreboard 46.6, wait 18.9, barrier 12.8 | 0 |
| MsgGateUpMix (36, 1, 1) | 4.35 | 14.9 | 16.5 | 17.4 | 0.21 | long scoreboard 49.1, short scoreboard 15.0, wait 13.6 | 16,128 |
| MsgGateApplyNormSplit (9, 8, 1) | 2.78 | 0.4 | 4.2 | 7.0 | 0.07 | long scoreboard 45.7, short scoreboard 32.4, wait 9.9 | 0 |

The baseline SWA launch is 128 CTAs, or 1.52 CTAs per SM across the grid. NCU reported **0.38 residency waves**, with four CTAs/SM permitted by registers and five by shared memory. Active occupancy was 12.6%. SWA barrier stalls alone were 5.1%. The residual's 64-CTA grid waited at cluster synchronization. Down and up/mix showed long-scoreboard stalls. The up/mix shared load conflicts scaled from 16,128 for one gate to 48,384 for three. Dense MMA was the bandwidth-heavy primary leg of Group A. In the warm reference timeline the 48 Group A fork-to-join spans summed to 1.298 ms. The primary span covered the complete 0.751 ms auxiliary span.

### Counter repeat on the accepted stack

| Representative node | NCU duration µs, W3 → W4 | Barrier stalls %, W3 → W4 | Other observations |
|---|---:|---:|---|
| Target SWA | 15.456 → 14.208 | 5.09 → 3.35 | DRAM throughput 31.52 → 34.23% of peak; eligible warps/scheduler 0.22 on both |
| BlockResidual | 6.784 → 6.368 | 51.58 → 39.69 | Achieved occupancy 7.52 → 17.94%; issue activity 4.25 → 9.80%; eligible warps/scheduler 0.04 → 0.11 |
| Gate down, three gates | 5.408 → 5.056 | 12.19 → 8.64 | DRAM 35.01 → 37.77%; long-scoreboard share 49.15 → 55.10% |
| Gate down, one gate | 4.288 → 4.160 | 12.83 → 12.23 | Long-scoreboard share 46.65 → 41.93% |

### Kernel headroom

The 4K figures below are from the final fixed capture unless marked merged. Weight/KV floors count each indicated logical byte once at 960 GB/s. They omit scratch traffic, reductions and scheduling. The Group A interval includes the Full-visit delta projection and gaps between kernel nodes. Percentages for individual kernels with overlapping prefetch should not be added.

| Scope | Wave 4 ms | Logical floor ms | Logical SOL |
|---|---:|---:|---:|
| MoE gate-up/down projections | 5.563 | 4.934 | 88.7% |
| Whole MoE through MLP convolution | 6.056 | 4.963 | 82.0% |
| 40 target SWA MMAs | 0.422 | 0.175 | 41.5% |
| Five drafter SWA MMAs, merged | 0.067 | 0.044 | 65.4% |
| Message gates, down/up/mix/norm | 0.360 | 0.118 | 32.7% |
| Group A fork-to-join, projection weights | 1.294 | 0.806 | 62.3% |
| Eight NVFP4 Full visits, L=55,232, incl. combine/write | 0.754 | 0.530 | 70.3% |
| Shared FP8 unembed, target | 0.528 | 0.495 | 93.8% |

Residual statistics, mix and norm summed to 0.522 ms at 4K and still showed 39.69% barrier stalls in the representative counter capture. Its inputs and state count vary across visits; a single bandwidth floor would obscure that dependency. Group A’s prepare / dense MMA / finish summed to 0.146 / 0.850 / 0.251 ms; its overlapped relative projection / clip-logits summed to 0.473 / 0.256 ms. Message gate down / up-mix / norm summed to 0.144 / 0.163 / 0.054 ms. The message gate weight floor counts both the down weights and forget/gain weights for 96 controller uses.

## Candidate ledger

Each row is a distinct screen. The four waves contain 16, 19, 32 and 37 screens, respectively (104 total). Negative latency deltas are faster. A/B IDs are filename suffixes under `.runs/`. Intermediate allocator changes and compiler spills remain visible for rejected probes. Only the exact winner entered release acceptance.

### Wave 1 · sparse MoE

| L | 1 hit | 2 | 3 | 4 | 5 | 6 | 7 | 8 | Projection jobs serving 5–8-hit experts |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 27 | 633 | 247 | 144 | 68 | 55 | 32 | 42 | 60 | 378/1470 (25.7%) |
| 4,096 | 768 | 289 | 167 | 101 | 65 | 29 | 14 | 28 | 272/1597 (17.0%) |
| 55,232 | 839 | 288 | 153 | 88 | 52 | 34 | 34 | 18 | 276/1644 (16.8%) |

Each visit has 64 routed slots. At four rows per tile, an expert with five through eight hits consumes two projection jobs per output panel. The four warps independently compute 16 output columns apiece. The projection uses no shared memory or CTA barriers. The baseline grid has 672 CTAs and 36 panel jobs per row tile. Across visits the three fixtures average 1.64, 1.78 and 1.83 grid-strides per gate or down projection.

Δ is candidate minus comparison binary in µs per verify round. B is the frozen baseline, F is `wave1-finish-conv`, V is `wave1-vector-prepare` and H is `wave1-hot-first`. The MoE columns come from the short fixed-proposal capture. After F, the timed interval includes the MLP convolution. The byte floor always counts the router and uniquely selected expert matrices. Register counts are per thread in the changed kernels, gate-up then down when different. VRAM is the maximum reported post-unload loss across the two A/B runs and the profile. The final column gives suffixes of the archived short/4K A/B JSON filenames.

| Probe | Ref | Δ27 µs | Δ4K µs | MoE ms / SOL | Max logit Δ 27 / 4K | Regs | Spill store/load B | VRAM | Verdict | A/B run IDs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1A Separate four/eight-row grids | B | +484.5 | +537.6 | 6.028 / 72.43% | 0 / 0 | 64 / 147,109 | 0/0 | 0 B | Drop | 1ec6fb73 / 8f18db31 |
| 1A Mixed four/eight-row grid | V | +249.4 | +166.2 | 5.801 / 75.27% | 0 / 0 | 64 | 112/80 | 0 B | Drop | adfcd05e / 092c3cc0 |
| 1A Adjacent CTAs for duplicate panels | H | +16.9 | +7.0 | 5.503 / 79.34% | 0 / 0 | 64 | 0/0 | 0 B | Drop | d0a907c9 / d0d7bb1d |
| 1B Two-warp hardware work distribution | B | +262.3 | +205.3 | 5.787 / 75.44% | 0 / 0 | 64 | 0/0 | 2 MiB | Drop | 27fcae13 / bcf3d269 |
| 1B Two-warp atomic queue | B | +278.4 | +253.3 | 5.818 / 75.04% | 0 / 0 | 64 | 0/0 | 0 B | Drop | 55e62bc9 / 2709ab9e |
| 1B One-warp persistent CTA | B | +435.3 | +479.1 | 5.947 / 73.41% | 0 / 0 | 80,79 | 0/0 | 0 B | Drop | 8f21107b / 1443a80a |
| 1B Bit-rate-only priority | B | +92.3 | +47.1 | 5.623 / 77.65% | 0 / 0 | 64 | 0/0 | 0 B | Drop | e8bc9130 / 0da0271a |
| 1B L2 128 B fetch hint | B | +218.9 | +239.9 | 5.614 / 77.78% | 0 / 0 | 64 | 0/0 | 0 B | Drop | 8167dfdf / 7f300c33 |
| 1B Adjacent-word trellis decoder | B | +282.2 | +287.2 | 5.677 / 76.91% | 0 / 0 | 64 | 0/0 | 0 B | Drop | 721082ce / 673fa4df |
| 1B Six CTAs/SM | V | +51.5 | +14.1 | 5.586 / 78.16% | 0 / 0 | 80,79 | 0/0 | 0 B | Drop | 31be007c / 73f02751 |
| 1B Seven CTAs/SM | V | +16.3 | +5.0 | 5.548 / 78.70% | 0 / 0 | 72 | 0/0 | 0 B | Drop | 8798323d / 3ffc370f |
| 1B Double tiles first, then 3.5-bit | V | -30.7 | -24.7 | 5.491 / 79.51% | 0 / 0 | 64 | 0/0 | 2 MiB | Keep H | 4b55c1c2 / e26a6bf7 |
| 1C Cluster router and top-8 | B | +253.6 | +246.4 | 5.787 / 75.45% | 0 / 0 | 34 | 0/0 | 0 B | Drop | a7b72acc / ad604e73 |
| 1C Finish + MLP SConv | B | -50.7 | -57.3 | 5.577 / 78.29% | 0 / 0 | 36 | 0/0 | 0 B | Keep F | e5ecd24d / 3e94a8b4 |
| 1C Vector compensated preparation | F | -56.4 | -47.9 | 5.526 / 79.02% | 0 / 0 | 36,32 | 0/0 | 0 B | Keep V | 901f3d29 / 79c98eca |
| 1D One-pass FP16, eight rows | V | +383.6 | +279.2 | 5.812 / 75.53% | 3.826 / 4.321 | 64 | 0/0 | 0 B | Drop | 8365ec72 / 6f38bc21 |

The split-grid hot path kept the common projection at 64 registers, but each projection acquired a second launch and a sparsely populated heavy grid. The in-grid alternative at the same register ceiling spilled in gate-up. Pairing consecutive CTAs on the same duplicated trellis panel also lost. Dispatching four cost buckets in the existing four-warp grid won at both lengths. Only the work descriptors change order. Token-to-expert mapping and expert-ID-ordered accumulation stay intact.

The clustered router held MMA partials in shared memory and preserved the existing reduction order while each cluster read weights for one token. The saved launch failed to pay for the extra weight reads. In the retained finish fusion, eight CTAs share one 128-channel panel across eight tokens. Each CTA publishes its rounded BF16 value to cluster shared memory. The consumer reads three preceding values, computes the same four-tap convolution, writes the rollback trace and adds the residual. The compensated preparation uses four contiguous channels per lane and writes high/residual half2 pairs in the original fragment layout.

The one-pass probe reused the clipped FP16 prefill input packing and FP16 MMA with four-instruction drains to FP32. Verify logit RMSE was 0.184 / 0.701 at short / 4K, with different expert routes and slower timing at both lengths. The approximate kernel was discarded.

### Wave 2 · target glue

The deltas below are candidate minus reference, in µs. The standard sample was three rounds of 18 interleaved pairs per context. The compact-scratch screen used 32 pairs per round. Launch counts are measured short fixed-proposal kernel instances. Ptxas registers refer to the changed hot kernels or overlapped branches. Every screened translation unit reported zero spill loads and stores. VRAM is the maximum before/after free-memory loss across the two A/B runs and the profile. Each evidence pair identifies the short and 4K `.runs/*-forge-ab-<id>.json` records.

| Candidate | Ref | Δ27 µs | Δ4K µs | Launches | Max logit Δ, 27 / 4K | Regs | VRAM | Verdict | A/B IDs |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 2A Output finish + attention SConv | W1 | -19.6 | -21.0 | 1364 | 0 / 0 | 40 | 0 B | Save F | d916652b / 75ffbd0b |
| 2A Eight-CTA output finish | P | +1.0 | +0.2 | 1100 | 0 / 0 | 40 | 0 B | Drop | c7f6fecc / 1f4f90e1 |
| 2A 128-bit compensated fragment stores | F | -2.8 | -6.6 | 1364 | 0 / 0 | 34 | 0 B | Drop | ab369c72 / 725570e4 |
| 2A Combine + gate/rotate/pack | F | -64.9 | -68.2 | 1316 | 0 / 0 | 40 | 0 B | Save C | 33e01709 / 8748eef6 |
| 2A QKVG finish + QKV prep | C | -46.0 | -56.3 | 1268 | 0 / 0 | 40 | 0 B | Save Q | cd43eb1a / 86216279 |
| 2B Aux-stream SWA cache write | Q | -90.2 | -92.3 | 1268 | 0 / 0 | 28 | 4 MiB | Save A | 75a23826 / 41f5d081 |
| 2B Cache CTAs inside Combine | A | +31.8 | +13.9 | 1228 | 0 / 0 | 40 | 0 B | Drop | 8e46ed70 / f08fb280 |
| 2B Issue relative branch first | A | +48.2 | +52.5 | 1268 | 0 / 0 | 48/40 | 8 MiB | Drop | 1e8d1234 / ecdb5b90 |
| 2C One-CTA residual apply + norm | A | -21.1 | -15.0 | 1220 | 0 / 0 | 38 | 0 B | Save N, superseded | 98175777 / e27f4583 |
| 2C Cluster residual stats + apply + norm | N | -54.3 | -55.2 | 1100 | 0 / 0 | 44 | 0 B | Save R | 9bb57498 / 1a381547 |
| 2C Cluster stats with direct input reads | P | +147.7 | +148.4 | 1100 | 0 / 0 | 48 | 2 MiB | Drop | a718a7f7 / d57b8ad6 |
| 2C Cluster stats/roots in distributed shared memory | P | +6.7 | +2.7 | 1100 | 0 / 0 | 44 | 0 B | Drop | e1e5ee69 / fdaac842 |
| 2C Register-only up/mix weights | R | +12.2 | +15.3 | 1100 | 0 / 0 | 40 | 0 B | Drop | 567612fe / 557543ea |
| 2C Register-only down weights | R | -0.7 | -2.3 | 1100 | 0 / 0 | 48 | 0 B | Drop | d5b68b6f / c999eb3e |
| 2C Round and pack gate partials at producer | R | -56.0 | -59.7 | 1100 | 0 / 0 | 48/40 | 0 B | Save P | 083c5090 / 1385b06c |
| 2C Twelve gate down splits | P | -1.9 | -27.6 | 1100 | 1.494 / 3.866 | 48/40 | 0 B | Drop | 670175c5 / 2d04c0c6 |
| 2C 32-channel up/mix tile | P | +6.1 | +3.9 | 1100 | 0 / 0 | 40 | 0 B | Drop | 033bd5a5 / 4ad17ba9 |
| 2C 128-channel up/mix tile | P | +11.5 | +9.6 | 1100 | 0 / 0 | 40 | 0 B | Drop | c8a2fff8 / 4a245b22 |
| 2C Compact gate scratch plus source cleanup | P | +0.9 | +4.1 | 1100 | 0 / 0 | 48/40 | 64 KiB | Drop compact layout | cad3d97e / 57695388 |

The saved checkpoints in order were W1 `wave1-best`, F `wave2-finish`, C `wave2-combine`, Q `wave2-qkv`, A `wave2-cache-fork`, N `wave2-apply-norm`, R `wave2-residual-cluster`, and P `wave2-gate-packed`. R subsumes the standalone N kernel. `wave2-best` includes the cleaned implementation and retains the original gate scratch spacing. The final DSO and current build share SHA-256 `cfc6ef1a1e94ebc999202f6f836c4a0ebb90e2ccd8f6bf7ae54c8fe444e1a5e3`.

### Wave 3 · attention and drafter

Δ is candidate minus named reference in microseconds. Errors are the maximum absolute difference and the largest RMSE of full fixed-proposal target logits across the screened contexts. Register counts are per thread for the changed kernel(s), target/draft for SWA. The launch column gives the structural change per round (fixed/merged where different). The final counts above were measured. VRAM loss is the maximum Forge post-unload reading across the A/B screens. Short and 4K merged were run for drafter candidates and SWA changes affecting both paths.

| Probe | Ref | Fixed 27 | Fixed 4K | Fixed 55K | Merged 27 | Merged 4K | Max / RMSE | Regs | Spill stores/loads B | Δ launches | VRAM loss B | Verdict | Fixed 27 / 4K A/B IDs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| SWA 16-key async double buffer | W2 | -13.4 | -85.6 | -72.5 | -14.9 | -77.7 | 0/0 | 152/133 | 0/0 | 0 | 0 | Save A | de178441 / c90cad67 |
| SWA four warps, 16 keys | A | +0.3 | -33.4 | -22.2 | +1.2 | -37.3 | 0/0 | 126/123 | 0/0 | 0 | 0 | Save F | 61338d17 / 2db5a58b |
| SWA two warps, 32 keys | A | +40.1 | +38.5 | +98.3 | +47.1 | +32.0 | 9.682/1.201 | 145/153 | 0/0 | 0 | 0 | Drop | 37c18937 / 6c64b2d1 |
| SWA four warps, 64 keys, one stage | A | +66.9 | +90.1 | +158.9 | +71.7 | +96.0 | 7.832/1.023 | 126/125 | 0/0 | 0 | 0 | Drop | e1092abf / 93e4cb12 |
| SWA shared matrix loads | F | -1.0 | -0.1 | -2.8 | -7.3 | -2.6 | 0/0 | 124/124 | 0/0 | 0 | 0 | Drop, inconclusive | 209ed30e / 32e03d52 |
| SWA live split limit in both kernels | F | +12.0 | +12.2 | +11.0 | +5.2 | +11.7 | 0/0 | 126/123 | 0/0 | 0 | 0 | Drop | 886e86d3 / 18bfca6f |
| SWA 21 target splits | F | +12.3 | -97.2 | +192.4 | +3.0 | -90.9 | 8.771/1.196 | 126/123 | 0/0 | 0 | 0 | Save 4K alternative | de66bc3b / e54e4729 |
| SWA 32 target splits | F | +23.4 | -33.5 | +110.9 | +30.9 | -30.9 | 4.804/1.087 | 126/123 | 0/0 | 0 | 0 | Save 4K alternative | 8c486cdf / 47e730e8 |
| NV 21 splits above 8K | F | +8.1 | +0.8 | +147.1 | — | — | 4.907/0.428 | 112 | 0/0 | 0 | 0 | Drop | 64d04d23 / 0c627f0e |
| NV 63 splits above 8K | F | +0.7 | -0.3 | +50.4 | — | — | 4.012/0.399 | 112 | 0/0 | 0 | 0 | Drop | 4c2c1176 / 8045ae48 |
| NV register ceiling 128 | F | -0.8 | -0.2 | -1.9 | — | — | 0/0 | 128 | 0/0 | 0 | 0 | Drop, inconclusive | b6a6ab0f / 789ef52b |
| NV early PV panels + direct K bytes | F | +0.7 | -0.9 | +18.0 | — | — | 0/0 | 112 | 0/0 | 0 | 0 | Drop | 4db73e43 / 3cf9a821 |
| NV paired combine, 64 threads | F | -2.0 | +9.7 | +10.4 | — | — | 0/0 | 40 | 0/0 | 0 | 0 | Drop | 6f88c168 / 8e002278 |
| NV expand V once in shared memory | F | -5.5 | -5.3 | +41.8 | — | — | 0/0 | 112 | 12/16 | 0 | 0 | Drop, spill | cb3dd598 / 54837807 |
| NV Q fragments in registers | F | -1.1 | +29.5 | +526.4 | — | — | 0/0 | 144 | 0/0 | 0 | 0 | Drop, 128 B stack | b9c92b50 / a8657502 |
| Selector tile-local 26-bit keys | F | -1.1 | +5.2 | — | -44.6 | -40.7 | 0/0 | 48 | 0/0 | 0 | 0 | Save T | 13cc1a9d / 5a3302ae |
| Fused target restore + both commits | T | -0.4 | -1.0 | — | -2.3 | +3.9 | 0/0 | 18 | 0/0 | 0/−2 | 0 | Drop | 68ea0c45 / 86b37d85 |
| 34-bit tile merge + two-warp final | T | +0.0 | +0.8 | — | -24.3 | -14.3 | 0/0 | 56/23 | 0/0 | 0 | 2097152 | Save M | 721cd651 / 80a495c3 |
| Cluster FP8 QKV + RoPE/write | M | +10.8 | +0.9 | — | +9.6 | +7.1 | 0/0 | 42 | 0/0 | 0/−5 | 0 | Drop | 28cd0c66 / d529b8e7 |
| Drafter norm + ConvPre | M | +2.1 | -0.5 | — | -9.8 | -8.6 | 0/0 | 40 | 0/0 | 0/−9 | 0 | Save N | 8968350d / 30e0c1a7 |
| FP8 projection 128-byte L2 hint | M | +0.2 | +0.2 | — | +43.4 | +58.7 | 0/0 | 42–46 | 0/0 | 0 | 0 | Drop | c28a3291 / adb406dc |
| Aux target commit concurrent with drafter store | N | +7.4 | +1.1 | — | -6.6 | +0.9 | 0/0 | 14/30 | 0/0 | 0 | 0 | Drop | fed74e96 / b9c4df3a |
| Eight-CTA UpMix + exact RMS | N | +199.2 | +203.9 | — | — | — | 0/0 | 40 | 0/0 | −48 | 0 | Drop | 29bd4acd / 184adea8 |
| Three physical SWA splits, grid-stride | N | +12.4 | +1325.4 | +1316.8 | -0.2 | +1512.4 | 0/0 | 121/96 | 0/0 | 0 | 0 | Drop | 8925ecd2 / cb7b573e |
| SWA contiguous-history copies | N | -7.0 | -12.5 | -13.8 | +1.7 | -4.6 | 0/0 | 126/122 | 0/0 | 0 | 0 | Save H | 4ce65c06 / 531594b9 |
| NV register Q + unrolled QK | N | +0.5 | +12.1 | +9.5 | — | — | 0/0 | 128 | 184/228 | 0 | 0 | Drop, spill | 3cc4cec2 / 503d6283 |
| NV transpose packed nibbles before scaling | H | +2.9 | +4.2 | +73.3 | — | — | 0/0 | 112 | 0/0 | 0 | 0 | Drop | 93396e0e / fbab5053 |
| SWA empty-split metadata + vector PV store | H | -14.0 | -21.6 | -31.3 | -20.6 | -4.7 | 0/0 | 124/122 | 0/0 | 0 | 0 | Save E | 22dce881 / 430c65b1 |
| FP8 preload next block of weights | H | +3.1 | -0.7 | — | +11.0 | +3.4 | 0/0 | 56–60 | 0/0 | 0 | 0 | Drop | 0b82920c / c8b0289a |
| Drafter 21 splits | E* | +1.1 | -0.5 | -0.9 | -4.6 | -3.9 | 0/0 | 119 | 0/0 | 0 | 0 | Drop, drafter drift | 8bdae296 / 9c865a4d |
| Drafter 16 splits | E* | -0.7 | -1.9 | +0.8 | -7.0 | -22.0 | 0/0 | 119 | 0/0 | 0 | 0 | Numerical alternate | 46941547 / a44210fd |
| Shared staging helper and selector cleanup | E | +2.1 | +0.4 | -7.9 | +0.6 | -0.4 | 0/0 | 125/119 | 0/0 | 0 | 2097152 | Final implementation | 237fbe1b / 661e5d00 |

A, F, T, M, N, H and E refer to the successive Forge saves `wave3-swa-async`, `wave3-swa-four`, `wave3-top-local`, `wave3-top-merge`, `wave3-normpre`, `wave3-swa-history`, and `wave3-swa-empty`. E* is the final cleaned stack. The numerical alternatives are `wave3-swa-s21-alt`, `wave3-swa-s32-alt` and `wave3-draft-s16-alt`.

- The final SWA kernel double-buffers 16-key BF16 tiles with 16-byte asynchronous copies. Four warps split the PV channels in half. Complete ring tiles use contiguous source addressing. Empty short-prefix CTAs write only peak and mass. The captured grids still have 16 target or 32 drafter splits. A physical three-split grid did not improve short fixed timing and cost 1.33 ms at 4K. Wider 32/64-key staging changed the split assignment and regressed.
- At 4K, target SWA with 16 / 21 / 32 splits took 0.466 / 0.456 / 0.516 ms. Corresponding MoE projection sums were 5.566 / 5.470 / 5.469 ms. At 55K, SWA took 0.478 / 0.465 / 0.519 ms and MoE took 5.692 / 5.881 / 5.730 ms. Matched route counts were 1,461 / 1,441 / 1,442 expert-visits at 4K and 1,506 / 1,553 / 1,517 at 55K. These comparisons used a frozen proposal. The altered target logits still changed expert routing. The 21- and 32-split variants remain available for numerical evaluation.
- At 55K the adaptive NV 21/63 split probes took 0.875/0.808 ms in `Nvfp4DecodeMma`. Moving V dequantization to shared memory raised static shared usage from 24,576 to 41,984 B and spilled. The register-Q probe at 144 registers had a 128 B local stack even though ptxas reported zero spills. Unrolling QK at a 128-register limit spilled. The selected Full attention implementation retains 42 splits and its 112-register ceiling.
- Within a 1,024-entry vocabulary tile the selector radix-sorts 26 significant bits. Its next pass merges 34-bit score/global-ID keys. Two warps merge the final four sorted lists, preserving the score order, signed-zero handling and ascending-ID tie break. Normalized `ConvPre` retains the BF16 boundary before projection and removes nine standalone norm launches in the production drafter path. Reversed A/B also favored the norm fusion at both lengths.
- A cluster spanning eight 288-channel slabs of each message-gate token pair computed the original RMS tree and matched target logits. Cutting 48 launches added about 0.20 ms per round. The separate up/mix and norm kernels remain active.
- Changing only the drafter to 16 splits saved 22.0 µs at 4K merged (16.3 µs with reversed order). Its top-16 candidate lists changed, and its sampled probability max/RMSE were 0.003520 / 0.000515. The 21-split drafter saved 3.9 µs with probability max/RMSE 0.003621 / 0.000521. Fixed target logits were identical in both cases.

### Wave 4 · stall-guided probes

Three rounds of interleaved A/B at T=8 and step 1 used the same frozen proposal at L=27 and the prompt tiled to 4,096 / 55,232 tokens. Positive Δ is slower. Merged screens were added for variants touching drafter attention. W, P, R and G denote `wave3-best`, `wave4-pipe2`, `wave4-residual-row` and `wave4-gatepipe`. Iso is the 4K Nsight change against that reference for SWA MMA plus its target combine, all residual kernels, all message gates, or the Group A elapsed span. For producer fusions and relocated prefetch the span can exclude work moved outside the fork. Errors are maximum absolute verify-logit difference and the largest RMSE across the three fixed contexts. VRAM loss is the largest observed request-level before/after difference across the screens. Registers refer to the probed kernels.

| Candidate | Ref | Fixed 27 µs | Fixed 4K µs | Fixed 55K µs | Merged 27 µs | Merged 4K µs | Iso Δ µs | Max / RMSE | Regs | Spill B | VRAM loss B | Verdict | Short A/B / 4K profile IDs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| Two stages, one CTA barrier/tile | W | -0.9 | -14.7 | -22.5 | -16.4 | -36.1 | -25.9 | 0/0 | 125/119 | 0 | 65536 | Keep P | b98f24c3 / bf19f028 |
| Three-stage ring | W | -3.7 | +13.7 | +13.5 | -10.8 | +6.9 | +18.3 | 0/0 | 123/119 | 0 | 2097152 | Drop | 3f57d260 / 79b7419c |
| Shared Q, 96-register cap | W | +12.3 | +0.2 | +10.1 | +8.8 | +18.3 | -0.6 | 0/0 | 79/91 | 0 | 0 | Drop | 05a7b03d / 5641eafc |
| Shared Q, 80-register cap | W | +15.5 | -9.7 | +10.4 | +17.2 | +1.0 | -6.8 | 0/0 | 79/79 | 0 | 0 | Drop | 42096fb2 / 63277407 |
| 10 target splits | W | +2.1 | +124.2 | -50.1 | — | — | +36.7 | 10.089/1.049 | 125 | 0 | 0 | Drop | 1d10c977 / e4424716 |
| 11 target splits | W | +0.1 | -1.1 | +169.5 | — | — | +55.2 | 5.503/1.006 | 125 | 0 | 0 | Drop | ebef6472 / 26d20a9d |
| 21 target splits | W | +9.2 | -102.7 | +196.2 | — | — | -3.8 | 8.771/1.196 | 125 | 0 | 0 | Drop | b5f9add2 / 6755ccd5 |
| Paired relative-bias loads | W | +17.9 | +58.2 | +68.9 | +22.6 | +68.5 | +52.0 | 0/0 | 126 | 0 | 0 | Drop | 05684525 / bd525ef3 |
| Eight warps / 32 PV channels | P | +4.2 | +15.6 | +48.2 | +10.8 | +23.0 | +21.2 | 0/0 | 95/96 | 0 | 0 | Drop | 64762a71 / 3c5b418c |
| Fast exponential | P | -1.1 | -50.1 | -45.0 | -0.6 | -47.5 | +0.5 | 3.978/0.571 | 123/116 | 0 | 0 | Drop | 2c9a2951 / 53bf7842 |
| Stage five tiles together | R | +8.4 | +84.7 | +83.1 | +7.0 | +121.0 | +94.6 | 0/0 | 125/124 | 0 | 0 | Drop | 9fed4e52 / 40a39880 |
| Four CTAs per residual cluster | P | +23.5 | +19.1 | +25.6 | — | — | +24.7 | 0/0 | 44 | 0 | 0 | Drop | 3b165f5b / 0d43dba2 |
| Two CTAs per residual cluster | P | +73.5 | +67.5 | +62.6 | — | — | +83.2 | 0/0 | 42 | 0 | 0 | Drop | 15e72d47 / 5b5d9813 |
| Small-B single-CTA prefill kernel | P | +183.4 | +189.1 | +203.2 | — | — | +197.7 | 0/0 | 48–71 | 0 | 0 | Drop | fb18f485 / 7f5df14e |
| Two-state single-CTA query specialization | P | +34.8 | +27.9 | +35.5 | — | — | +39.0 | 0/0 | 44 | 0 | 0 | Drop | 282ae1ab / bdeebe0c |
| Split arrival/wait + two-state preload | P | -0.1 | -4.8 | -0.7 | — | — | -4.1 | 0/0 | 42/52 | 0 | 0 | Drop | 2fa7780d / a5bd2cd0 |
| One CTA finishes each residual row | P | -64.6 | -62.2 | -62.7 | -65.3 | -60.8 | -78.4 | 0/0 | 43 | 0 | 2097152 | Keep R | 01f42e34 / 41c833ab |
| Pad rank and output shared strides | P | -0.4 | -6.5 | -2.9 | — | — | -6.1 | 0/0 | 40 | 0 | 0 | Inconclusive | d2644657 / acfb6c0b |
| Down + up/mix, one cluster/gate | P | +414.4 | +411.8 | +427.5 | — | — | +432.9 | 0/0 | 56 | 0 | 0 | Drop | 6119a66b / 3f68e22d |
| Down + up/mix, two clusters/gate | P | +240.1 | +234.5 | +240.2 | — | — | +258.1 | 0/0 | 40 | 0 | 0 | Drop | 9587dce1 / f65aec47 |
| Async down-projection weight panels | R | -14.4 | -14.2 | -13.7 | -10.4 | -9.1 | -6.7 | 0/0 | 48 | 0 | 0 | Keep G | fb5e700a / 0e46dd08 |
| Warp-only message norm reduction | G | -6.1 | -2.1 | -1.7 | — | — | -2.8 | 0/0 | 40 | 0 | 0 | Drop on reverse | da6e100c / 0047c318 |
| QKVG preparation in message norm | P | +34.8 | +35.0 | +44.1 | — | — | -35.2 | 0/0 | 40/27 | 0 | 0 | Drop | 1260b229 / 27e3f748 |
| Prefetch half of QKVG in prepare | P | +7.9 | +2.6 | -1.4 | — | — | +3.0 | 0/0 | 28/72 | 0 | 0 | Inconclusive | dbade5fe / 49abf6a9 |
| Prefetch all QKVG in prepare | P | +130.3 | +118.3 | +122.2 | — | — | +128.4 | 0/0 | 28/72 | 0 | 0 | Drop | 34d6012d / 71b45373 |
| Previous MoE finish prefetches quarter | R | +48.2 | +46.9 | +47.8 | — | — | -77.4 | 0/0 | 36 | 0 | 0 | Drop | 5f1302c8 / 1f7d2b52 |
| Previous MoE finish prefetches half | R | +79.1 | +72.3 | +73.5 | — | — | -148.8 | 0/0 | 36 | 0 | 0 | Drop | fc7fbdd2 / fcb5f5e3 |
| Previous MoE finish prefetches all | R | +135.8 | +133.7 | +145.6 | — | — | -197.5 | 0/0 | 36 | 0 | 0 | Drop | bc435810 / 19fc02b9 |
| Four dense K splits | R | +83.4 | +160.4 | +84.0 | — | — | +76.7 | 4.745/0.910 | 72 | 0 | 0 | Drop | 670d7714 / 5e80631d |
| Six dense K splits | R | +61.7 | +22.3 | -13.5 | — | — | +46.5 | 7.419/0.904 | 72 | 0 | 0 | Drop | df81361c / ff47fcdf |
| Four-warp QKVG finish | R | +69.5 | +59.3 | +58.1 | — | — | +72.7 | 0/0 | 48 | 0 | 0 | Drop | 8d98810a / 75b54681 |
| Pad relative-logit shared matrices | R | -2.9 | -1.7 | -2.1 | — | — | +8.8 | 0/0 | 40 | 0 | 0 | Inconclusive | 7f942964 / 18803cd5 |
| Prefetch first segment of each K split | G | +19.9 | +21.9 | +32.5 | — | — | +13.1 | 0/0 | 28/72 | 0 | 0 | Drop | bb6e5b79 / a9469a60 |
| SWA issues O-projection prefetch | G | +24.0 | +90.6 | +94.1 | — | — | -93.0 | 0/0 | 127/119 | 0 | 0 | Drop | 7007569f / 2e1a0dc5 |
| Disable prepare prefetch | G | +38.2 | +36.3 | +33.1 | — | — | +29.9 | 0/0 | 27 | 0 | 0 | Drop | 74b3b92a / fa51dc9a |
| Prefetch eighth of QKVG | G | +4.5 | +3.2 | +6.5 | — | — | +1.3 | 0/0 | 27 | 0 | 0 | Drop | 6a06cf65 / 19ea1581 |
| Remove retired root scratch and empty async commit | G | -4.6 | -2.3 | -5.3 | — | — | -2.2 | 0/0 | 43/125 | 0 | 0 | Final | c3da075c / 35335eec |

- The two-stage pipeline waits for the current copy and synchronizes once before issuing the next copy into the retired buffer. It preserves the order of QK, online softmax and PV. The three-stage ring and staging an entire five-tile batch increased kernel time. Neither the 79-register target nor 80/88/168-CTA split grids produced a substantial isolated win. No approximate probe cleared the 40 µs isolated-speedup threshold with small RMSE.
- All eight residual CTAs still compute statistics. After the first cluster barrier, each active CTA handles all channels of one query and reduces its 32 RMS roots in local shared memory. The second cluster barrier and its global roots disappear, and T=8 needs only statistics scratch. The original arithmetic tree is preserved. Merely shrinking the cluster to two/four CTAs or doing all two-state statistics and mixing within a CTA was slower.
- The down projection double-buffers BF16 weight panels per warp while preserving all 15 split boundaries. One/two clusters per gate did successfully fuse down and up/mix in shared rank storage. The resulting gate interval rose to 0.802/0.628 ms despite eliminating 48 launches. Two initial no-op control builds were identified by their kernel names and excluded. The table uses the verified fused launches.
- Packing QKVG at the preceding message-gate norm removed 24 launches and shortened the Group A span, but put work ahead of the fork and slowed round wall. Moving QKVG prefetch into the previous MoE finish reduced the Group A span by up to 197 µs and increased the previous `FinishConv` sum from 113 to 456 µs. Moving output-weight prefetch into SWA increased the attention interval. No Group A variant improved end-to-end timing consistently. The measured auxiliary overlap provided no additional serial pocket for 4D.

## Forge evidence

Wave 4 state dumps matched Wave 3 byte-for-byte across touched NVFP4 blocks, SWA ring slots and convolution histories at 1,021, 4,096 and 55,232 positions. Width-2 and width-7 boundary replays and a 64-token prefill also matched. Saved numerical alternatives `wave3-swa-s21-alt`, `wave3-swa-s32-alt` and `wave3-draft-s16-alt` are outside the accepted stack. See the Wave 3 ledger for their routing and drafter probability changes.

- final-w3 ab — `20261204T111435.199875Z-forge-ab-a91472af.json`, `20261204T111448.438882Z-forge-ab-61adaf61.json`, `20261204T111511.302206Z-forge-ab-dfda1fc3.json`, `20261204T111525.339337Z-forge-ab-83321670.json`, `20261204T111559.244377Z-forge-ab-20a3b7f7.json`.
- final-p0 ab — `20261204T111437.694810Z-forge-ab-bae34abb.json`, `20261204T111451.183667Z-forge-ab-32e50905.json`, `20261204T111514.111306Z-forge-ab-5c7ede5c.json`, `20261204T111528.337919Z-forge-ab-512cb87a.json`, `20261204T111602.178081Z-forge-ab-798f0c04.json`.
- final profile — `20261204T111445.748221Z-forge-profile-dae42605.json`, `20261204T111459.572289Z-forge-profile-d0b154c8.json`, `20261204T111522.405906Z-forge-profile-8f1d5dbc.json`, `20261204T111536.636618Z-forge-profile-e985bbf4.json`, `20261204T111610.635986Z-forge-profile-0ea5bee9.json`.
- final-moe profile — `20261204T111507.863643Z-forge-profile-468d7720.json`, `20261204T111544.931690Z-forge-profile-83bb3cc5.json`, `20261204T111619.039814Z-forge-profile-2d08fd2f.json`.
- final ptxas — `20261204T111624.799549Z-forge-ptxas-d10cb82f.json`.
- best run — `20261204T111625.952304Z-forge-run-36e21ff0.json`.

- Wave 1 best ab — `20261204T085442.030436Z-forge-ab-0d931f36.json`, `20261204T085445.347896Z-forge-ab-c9b33a31.json`, `20261204T085459.642846Z-forge-ab-e7346986.json`.
- Wave 1 best-save run — `20261204T085513.657894Z-forge-run-2c85a948.json`.
- Wave 2 final-phase0 ab — `20261204T091244.816916Z-forge-ab-195ec714.json`, `20261204T091254.235527Z-forge-ab-0dc1cfe3.json`, `20261204T091314.875775Z-forge-ab-7da70e00.json`.
- Wave 2 best run — `20261204T091342.000037Z-forge-run-cb5d0eb3.json`.
- Wave 3 final-phase0 ab — `20261204T093633.449740Z-forge-ab-29d2ca75.json`, `20261204T093642.261799Z-forge-ab-d34140eb.json`, `20261204T093655.520594Z-forge-ab-8b9f8b1e.json`, `20261204T093704.841836Z-forge-ab-6c6c539f.json`, `20261204T093729.563081Z-forge-ab-9608affe.json`.
- Wave 3 best run — `20261204T093750.038459Z-forge-run-952869c6.json`.
