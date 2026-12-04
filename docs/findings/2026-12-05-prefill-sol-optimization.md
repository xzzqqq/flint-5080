# Prefill SOL on the RTX 5080

Production `p5-best` prefills the 48 coding-agent prompts at **8,831 tok/s** with 2,048-token chunks. The same 1,325,569 prompt tokens took **150.10 s**, down from 246.65 s with `@prefill-opt-agent48`. The four-case `agent` run reached **8,878 tok/s**. Option B retains the measured pooled continuation KL of 0.0016963, above the original 0.0015 arbitration threshold. After restoring reference attention arithmetic for 9–32 rows, all seven GPU acceptance groups passed.

## Production HTTP measurements

One RTX 5080, remote loopback, EXL3 3.3 bpw, block-128 FP8 unembed and DFlash 2 drafter, NVFP4 Full KV, BF16 SWA, CUDA Graphs, verify width eight, zero snapshots and 512 MiB reserve. The server selected the default chunk size without a launch override. Both comparison archives identify the expected server differences (chunk size and auto-sized context). The agent workloads, sampling settings, rounds and warmups match their historical counterparts. Ready capacity was 265,536 positions.

| Suite | Requests | Prompt tokens | Prefill s | Prefill tok/s | Rate vs prior | TPOT ms/round | Decode tok/s | Finish |
|---|---|---|---|---|---|---|---|---|
| agent48 | 48 | 1,325,569 | 150.098 | 8,831.3 | 1.643× | 11.467 | 422.81 | 48 tool_calls |
| agent | 12 | 330,918 | 37.275 | 8,877.7 | 1.641× | 11.535 | 406.53 | 12 tool_calls |
| short | 9 | 4,281 | 0.554 | 7,733.0 | — | 10.640 | 436.80 | 9 length |

Agent48 used one cold round and zero warmups. Agent and short used one warmup and three measured rounds. Agent48 delivered 12,935 post-first tokens in 2,668 speculative rounds. Summed client request time was 181.79 s versus 287.94 s historically. The previous run emitted 18,449 post-first tokens at 5.60 tokens/round, including one 8,192-token length stop. This run emitted 12,935 at 4.85 tokens/round and all 48 requests finished in tool calls. Pooled decode consequently fell from 459.17 to 422.81 tok/s while pooled round latency improved from 12.20 to 11.47 ms. The paired per-case decode-throughput interval includes parity. Rates above divide pooled token counts by pooled time.

### Four-case agent medians

| Case | Prompt tokens | Prefill ms | Prefill tok/s | Speedup | TPOT ms/round | Decode tok/s | Finish |
|---|---|---|---|---|---|---|---|
| django__django-11099 | 10817 | 1,071.6 | 10,094 | 1.694× | 11.104 | 433.92 | 3 tool_calls |
| pydata__xarray-4687 | 16937 | 1,722.5 | 9,833 | 1.687× | 11.548 | 534.38 | 3 tool_calls |
| pallets__flask-5014 | 27320 | 2,925.3 | 9,339 | 1.659× | 11.167 | 317.03 | 3 tool_calls |
| psf__requests-1142 | 55232 | 6,706.7 | 8,235 | 1.612× | 11.847 | 406.36 | 3 tool_calls |

### Agent48 by workload quartile

| Quartile | Cases | Prompt tokens | Prefill s | Prefill tok/s | Speedup | TPOT ms/round | Decode tok/s |
|---|---|---|---|---|---|---|---|
| Q1 | 12 | 123,071 | 20.97 → 12.39 | 5,869 → 9,934 | 1.692× | 11.78 → 11.31 | 430.1 → 429.2 |
| Q2 | 12 | 248,576 | 43.84 → 26.06 | 5,669 → 9,538 | 1.682× | 12.28 → 11.33 | 495.6 → 394.6 |
| Q3 | 12 | 352,471 | 64.04 → 38.54 | 5,504 → 9,145 | 1.662× | 12.05 → 11.52 | 433.3 → 480.3 |
| Q4 | 12 | 601,451 | 117.80 → 73.10 | 5,106 → 8,227 | 1.611× | 12.51 → 11.78 | 420.2 → 427.6 |

### Paired case-median comparisons

Geometric means of candidate/baseline ratios with paired bootstrap 95% intervals (2,000 resamples, seed 42). A latency ratio below one is faster.

| Metric | Agent48 (48 pairs) | Agent (4 pairs) |
|---|---|---|
| prefill_ms | 0.6004 [0.5970, 0.6041] | 0.6015 [0.5916, 0.6133] |
| client_ttft_ms | 0.6075 [0.6040, 0.6110] | 0.6048 [0.5960, 0.6151] |
| client_e2e_ms | 0.6294 [0.6054, 0.6512] | 0.6287 [0.6187, 0.6389] |
| server_tpot_ms | 0.9489 [0.9456, 0.9520] | 0.9513 [0.9486, 0.9554] |
| server_decode_tok_s | 1.0332 [0.9998, 1.0655] | 1.0401 [1.0266, 1.0538] |

### Short prompts and streaming smoke

| Run | Case | Prompt tokens | Median prefill ms | TPOT ms/round | Decode tok/s | Finish |
|---|---|---|---|---|---|---|
| short | short_chat | 63 | 29.16 | 10.47 | 547.1 | length |
| short | short_debug | 273 | 45.51 | 10.72 | 419.6 | length |
| short | short_review | 1091 | 109.96 | 10.67 | 368.9 | length |
| temperature | short_chat | 63 | 30.21 | 11.77 | 486.5 | length |
| temperature | short_debug | 273 | 46.39 | 11.03 | 571.1 | length |
| temperature | short_review | 1091 | 111.55 | 11.21 | 330.7 | length |

HTTP canaries passed 6/6 (math_reasoning, code_bugfix, tool_call_single, tool_call_multi, stop_sequence, utf8_stream_parity). The streaming smoke used temperature 1.0, seed 5080, zero warmup and one round. Its results are recorded here because the request specified `--no-archive`.

## Forge progression

Step 0 at position zero on the resident FP8/NVFP4 model, 65,536 KV positions and 450 MiB scratch. Each cell is total median wall milliseconds. The original replay limit was 1,024 rows.

| Wave | Candidate | T=1024 ms | T=2048 ms | Run |
|---|---|---|---|---|
| 0 | prefill-sol-base | 155.01 | — | [20261204T121910.852272Z-forge-run-81401bc6](../../.runs/20261204T121910.852272Z-forge-run-81401bc6.json) |
| 1 | moe-p1-best | 128.19 | — | [20261204T123835.242119Z-forge-run-65920030](../../.runs/20261204T123835.242119Z-forge-run-65920030.json) |
| 2 | dense-p2-best | 117.63 | — | [20261204T125551.741366Z-forge-run-be156c69](../../.runs/20261204T125551.741366Z-forge-run-be156c69.json) |
| 3 | attn-p3-best | 109.91 | — | [20261204T131706.621268Z-forge-run-45cc35d3](../../.runs/20261204T131706.621268Z-forge-run-45cc35d3.json) |
| 4A | aux-p4a-best | 102.65 | — | [20261204T135039.495508Z-forge-run-395eb797](../../.runs/20261204T135039.495508Z-forge-run-395eb797.json) |
| 4B | aux-p4b-best | 94.72 | 200.95¹ | [20261204T143555.557356Z-forge-run-19caef98](../../.runs/20261204T143555.557356Z-forge-run-19caef98.json) |
| 5 | p5-t2048-base | 95.52 | 235.69 | [20261204T144707.904124Z-forge-run-8adba179](../../.runs/20261204T144707.904124Z-forge-run-8adba179.json) |
| 5 | p5-exact | 95.02 | 191.43 | [20261204T151746.150817Z-forge-run-51d74f6d](../../.runs/20261204T151746.150817Z-forge-run-51d74f6d.json) |
| 5 | p5-moe | 92.63 | 187.14 | [20261204T151735.651787Z-forge-run-b8e4123b](../../.runs/20261204T151735.651787Z-forge-run-b8e4123b.json) |
| 5 | p5-dense | 92.29 | 185.19 | [20261204T151752.348593Z-forge-run-9e2733dd](../../.runs/20261204T151752.348593Z-forge-run-9e2733dd.json) |
| 5 | p5-best | 91.10 | 182.71 | [20261204T152623.009195Z-forge-run-fe43ef4e](../../.runs/20261204T152623.009195Z-forge-run-fe43ef4e.json) |

¹ Wave 5 replayed the saved Wave 4B binary with internal subchunks. The unlocked single chunk initially made gate/up slower: 72 MiB of FP16 activations exceed the 64 MiB L2. Grouping eight-row activation blocks by expert, scheduling stripes of output panels, and using a 96-row register tile brought the two MoE projections to 43.30 ms per 1,024 tokens at T=2048. Scaled FP16 drains once per trellis segment, and shared output scales and row bounds keep the epilogue spill-free. The final median was 91.36 ms per 1,024 tokens, above the 85 ms search target.

### Nsight attribution

| Capture | MoE MMA ms | Dense MMA ms | SWA ms | Full MMA ms | All kernels ms | Wall ms | Gap ms | Record |
|---|---|---|---|---|---|---|---|---|
| Wave 0 | 76.70 | 27.04 | 9.94 | 1.73 | 150.30 | 154.58 | 4.28 | [20261204T121934.130396Z-forge-profile-fd3045dc](../../.runs/20261204T121934.130396Z-forge-profile-fd3045dc.json) |
| Wave 1 | 49.16 | 27.15 | 9.95 | 1.74 | 123.30 | 127.75 | 4.44 | [20261204T123839.879969Z-forge-profile-0818dbe8](../../.runs/20261204T123839.879969Z-forge-profile-0818dbe8.json) |
| Wave 2 | 49.08 | 17.16 | 9.93 | 1.73 | 113.01 | 117.31 | 4.29 | [20261204T125606.335293Z-forge-profile-3923dc55](../../.runs/20261204T125606.335293Z-forge-profile-3923dc55.json) |
| Wave 3 | 49.15 | 17.04 | 2.88 | 0.91 | 105.10 | 109.45 | 4.35 | [20261204T131711.208460Z-forge-profile-2b361ed5](../../.runs/20261204T131711.208460Z-forge-profile-2b361ed5.json) |
| Wave 4A | 51.05 | 17.14 | 2.90 | 0.92 | 101.66 | 102.50 | 0.84 | [20261204T135112.039409Z-forge-profile-563adf46](../../.runs/20261204T135112.039409Z-forge-profile-563adf46.json) |
| Wave 4B | 50.98 | 17.05 | 3.36 | 0.88 | 94.02 | 94.73 | 0.71 | [20261204T143521.300477Z-forge-profile-318921ab](../../.runs/20261204T143521.300477Z-forge-profile-318921ab.json) |
| Wave 5, 1024 | 46.65 | 18.24 | 3.32 | 0.87 | 89.99 | 90.69 | 0.70 | [20261204T152722.291465Z-forge-profile-88aeed03](../../.runs/20261204T152722.291465Z-forge-profile-88aeed03.json) |
| Wave 5, 2048 | 86.60 | 34.88 | 9.54 | 2.85 | 180.56 | 181.38 | 0.82 | [20261204T152658.190532Z-forge-profile-16a0bef1](../../.runs/20261204T152658.190532Z-forge-profile-16a0bef1.json) |

The Wave 5 Dense Q/K/V/gate measurement includes WHT, BF16 writeback and query clip. Wave 3 accelerated probability/value multiplication and NVFP4 query/key scoring. Wave 4A moved MoE WHT and BF16 rounding into projection writeback, vectorized expert reduction and captured steady-state prefill graphs. Wave 4B removed the materialized relative-logits matrix, computed near-window relative bias inside attention, and combined residual and controller preparation.

At T=2048 the final profile had 1,493 launches and 99.55% GPU activity. Peak scratch was 436.56 MiB with 13.44 MiB free in MoE, 81.41 MiB free during Dense and 19.91 MiB free at four NVFP4 attention splits. Five consecutive 2,048-row chunks matched eager execution through position 8,192. Ordinary candidate unloads and the repeated Nsight capture measured zero loss; the first T=1024 profiler capture reported 64 KiB.

### ptxas resources on sm_120a

| Kernel | Registers/thread | Static SMEM B/CTA | Spill loads B | Spill stores B |
|---|---|---|---|---|
| `GroupedMoePrefill<1152>` | 128 | 4360 | 0 | 0 |
| `GroupedMoePrefill<2304>` | 128 | 4360 | 0 | 0 |
| `PrepareFragments<1152, false>` | 28 | 0 | 0 | 0 |
| `PrepareFragments<2304, false>` | 26 | 0 | 0 | 0 |
| `FinishAccumPrefill` | 38 | 0 | 0 | 0 |
| `DenseMmaPrefill<3072, false>` | 168 | 0 | 0 | 0 |
| `DenseMmaPrefill<2304, false>` | 167 | 0 | 0 | 0 |
| `DenseMmaPrefill<2304, true>` | 128 | 4096 | 0 | 0 |
| `SwaPrefillMma<true, true>` | 168 | 37888 | 0 | 0 |
| `Nvfp4PrefillMma<true, true>` | 208 | 44544 | 0 | 0 |
| `ResidualRows<4, true>` | 72 | 2592 | 0 | 0 |
| `PrefillMixNorm` | 48 | 512 | 0 | 0 |

At T=2048 the final 48 gate/up and 48 down launches cost 55.18 and 31.42 ms. Dense Q/K/V/gate and O cost 25.62 and 9.26 ms. The 40 SWA and eight NVFP4 visits cost 9.54 and 2.85 ms. Inside the work left after the projections, expert input preparation took 11.38 ms and controller MixNorm took 5.37 ms. The 85 ms per 1,024-token target remains open.

All 33 entries across the MoE and Dense translation units reported zero spills. The attention rows above describe wide projected kernels. The corrected build also emitted two short-prefill kernels: SWA used 184 registers and 32,768 B static shared memory, and NVFP4 Full used 208 registers and 35,328 B. All 22 entries in the corrected attention translation unit reported zero spill loads and stores. [20261204T164914.882038Z-forge-ptxas-e9fd7130](../../.runs/20261204T164914.882038Z-forge-ptxas-e9fd7130.json)

### Rejected candidates

- **Dense cuBLAS FP16.** T=1024, 118.18 ms. Writing dequantized weights and performing the GEMM lost to the register path. [20261204T124952.851609Z-forge-run-90ef4805](../../.runs/20261204T124952.851609Z-forge-run-90ef4805.json)
- **Dense cooperative SMEM.** T=1024, 119.33 ms. Cooperative staging did not recover the cost of synchronization. [20261204T125544.962413Z-forge-run-b875ea40](../../.runs/20261204T125544.962413Z-forge-run-b875ea40.json)
- **MoE cooperative 128 × 128.** T=2048, 304.91 ms. At 2,048 tokens this was slower than the expert-striped register tiles. [20261204T145040.701942Z-forge-run-b80e7335](../../.runs/20261204T145040.701942Z-forge-run-b80e7335.json)
- **Custom rank-64 controller.** T=1024, 98.67 ms. The fused controller lost to the paired cuBLAS projection. [20261204T141842.262510Z-forge-run-d8414dfa](../../.runs/20261204T141842.262510Z-forge-run-d8414dfa.json)
- **Fused MoE finish and SConv.** T=1024, 107.92 ms. The vectorized BF16 finish followed by the standalone convolution was faster in the eager screen. [20261204T132529.404592Z-forge-run-33f4fe92](../../.runs/20261204T132529.404592Z-forge-run-33f4fe92.json)
- **Dual-stream prefill.** T=1024, 95.83 ms. Overlapping the auxiliary projection branch lost to the single-stream graph. [20261204T142249.100964Z-forge-run-971731a1](../../.runs/20261204T142249.100964Z-forge-run-971731a1.json)

## Wave 6 arbitration and HTTP choice

### Fixed-proposal decode

| Prompt | Reference ms | p5-best ms | Latency change | Verify logits RMSE | Committed state RMSE |
|---|---:|---:|---:|---:|---:|
| short_math | 8.984082 | 8.981721 | -0.026% | 0 | 0 |
| 4,096 tokens | 10.041523 | 10.036432 | -0.051% | 0 | 0 |

### Teacher-forced continuation

Reference `prefill-sol-base`. Forge prefills the prompt in up to 256-row batches and scores one continuation position per forward. The reference supplies greedy tokens through EOS or 256 positions. KL uses every scored position.

| Candidate | Case | Positions | Mean KL | p95 KL | Max KL | Top-1 | Nonfinite |
|---|---|---:|---:|---:|---:|---:|---:|
| `p5-best` | Django | 55 | 0.0009805 | 0.0027291 | 0.0302187 | 100.000% | 0 |
| `p5-best` | xarray | 125 | 0.0035664 | 0.0222853 | 0.0917685 | 100.000% | 0 |
| `p5-best` | Flask | 113 | 0.0014880 | 0.0088543 | 0.0326581 | 100.000% | 0 |
| `p5-best` | Requests | 256 | 0.0010288 | 0.0065046 | 0.0352770 | 99.609% | 0 |
| `p5-best` | Pooled | 549 | 0.0016963 | 0.0109169 | 0.0917685 | 99.818% | 0 |
| `p5-exact` | Django | 55 | 0.0022184 | 0.0167944 | 0.0645030 | 100.000% | 0 |
| `p5-exact` | xarray | 125 | 0.0024830 | 0.0175795 | 0.0561019 | 100.000% | 0 |
| `p5-exact` | Flask | 113 | 0.0013271 | 0.0078548 | 0.0458465 | 99.115% | 0 |
| `p5-exact` | Requests | 256 | 0.0010821 | 0.0064642 | 0.0303349 | 99.219% | 0 |
| `p5-exact` | Pooled | 549 | 0.0015653 | 0.0098492 | 0.0645030 | 99.454% | 0 |
| `attn-p3-exact` | Django | 55 | 0.0000000 | 0.0000000 | 0.0000000 | 100.000% | 0 |
| `attn-p3-exact` | xarray | 125 | 0.0000000 | 0.0000000 | 0.0000000 | 100.000% | 0 |
| `attn-p3-exact` | Flask | 113 | 0.0000000 | 0.0000000 | 0.0000000 | 100.000% | 0 |
| `attn-p3-exact` | Requests | 256 | 0.0000000 | 0.0000000 | 0.0000000 | 100.000% | 0 |
| `attn-p3-exact` | Pooled | 549 | 0.0000000 | 0.0000000 | 0.0000000 | 100.000% | 0 |

The mean KL limit was 0.0015 and the Top-1 minimum was 99%. Only `attn-p3-exact` passed both gates. The two Wave 5 builds also used different MoE drain cadences, so the gate failure that persists in `p5-exact` cannot be attributed solely to the longer drain.

### HTTP chunk-size comparison

The historical run used one warmup and three measured rounds. Wave 6 used zero warmup and one round. Per-case historical values are medians. Pooled prefill milliseconds are per four-prompt sweep, and pooled rates are ratios of sums. TPOT is server milliseconds per speculative round. Decode tok/s counts generated tokens after the first token of each request. Speedup compares prefill latency to the historical run.

### Historical `@prefill-opt-agent`

| Case | Prompt tokens | Prefill ms | Prefill tok/s | Speedup | TPOT ms | Decode tok/s | Finish reasons |
|---|---:|---:|---:|---:|---:|---:|---|
| Django | 10,817 | 1,814.9 | 5,960 | 1.000× | 11.71 | 411.4 | 3 tool_calls |
| xarray | 16,937 | 2,906.1 | 5,828 | 1.000× | 12.06 | 507.5 | 3 tool_calls |
| Flask | 27,320 | 4,852.6 | 5,630 | 1.000× | 11.76 | 308.2 | 3 tool_calls |
| Requests | 55,232 | 10,812.4 | 5,108 | 1.000× | 12.47 | 396.6 | 3 tool_calls |
| Pooled | 110,306 | 20,386.0 | 5,411 | 1.000× | 12.13 | 393.5 | 12 tool_calls |

Ready capacity 268,032 tokens. All prompts had zero cached prefix tokens.

### KLD-clean `attn-p3-exact`, c1024

| Case | Prompt tokens | Prefill ms | Prefill tok/s | Speedup | TPOT ms | Decode tok/s | Finish reasons |
|---|---:|---:|---:|---:|---:|---:|---|
| Django | 10,817 | 1,321.2 | 8,187 | 1.374× | 11.09 | 434.6 | 1 tool_calls |
| xarray | 16,937 | 2,127.1 | 7,962 | 1.366× | 11.48 | 518.3 | 1 tool_calls |
| Flask | 27,320 | 3,577.0 | 7,638 | 1.357× | 11.22 | 353.7 | 1 tool_calls |
| Requests | 55,232 | 8,079.4 | 6,836 | 1.338× | 11.86 | 412.7 | 1 tool_calls |
| Pooled | 110,306 | 15,104.7 | 7,303 | 1.350× | 11.55 | 416.9 | 4 tool_calls |

Ready capacity 268,032 tokens. All prompts had zero cached prefix tokens.

### KLD-clean `attn-p3-exact`, c2048

| Case | Prompt tokens | Prefill ms | Prefill tok/s | Speedup | TPOT ms | Decode tok/s | Finish reasons |
|---|---:|---:|---:|---:|---:|---:|---|
| Django | 10,817 | 1,438.1 | 7,522 | 1.262× | 11.92 | 404.2 | 1 tool_calls |
| xarray | 16,937 | 2,158.0 | 7,848 | 1.347× | 11.55 | 560.7 | 1 tool_calls |
| Flask | 27,320 | 3,630.0 | 7,526 | 1.337× | 11.19 | 354.6 | 1 tool_calls |
| Requests | 55,232 | 8,178.9 | 6,753 | 1.322× | 11.84 | 413.3 | 1 tool_calls |
| Pooled | 110,306 | 15,405.1 | 7,160 | 1.323× | 11.63 | 420.6 | 4 tool_calls |

Ready capacity 265,536 tokens. All prompts had zero cached prefix tokens.

### KLD-flagged `p5-best`, c1024

| Case | Prompt tokens | Prefill ms | Prefill tok/s | Speedup | TPOT ms | Decode tok/s | Finish reasons |
|---|---:|---:|---:|---:|---:|---:|---|
| Django | 10,817 | 1,117.3 | 9,681 | 1.624× | 11.18 | 431.0 | 1 tool_calls |
| xarray | 16,937 | 1,802.7 | 9,396 | 1.612× | 11.53 | 533.4 | 1 tool_calls |
| Flask | 27,320 | 3,043.1 | 8,978 | 1.595× | 11.12 | 415.8 | 1 tool_calls |
| Requests | 55,232 | 6,965.7 | 7,929 | 1.552× | 11.85 | 405.8 | 1 tool_calls |
| Pooled | 110,306 | 12,928.8 | 8,532 | 1.577× | 11.57 | 433.0 | 4 tool_calls |

Ready capacity 268,032 tokens. All prompts had zero cached prefix tokens.

### KLD-flagged `p5-best`, c2048

| Case | Prompt tokens | Prefill ms | Prefill tok/s | Speedup | TPOT ms | Decode tok/s | Finish reasons |
|---|---:|---:|---:|---:|---:|---:|---|
| Django | 10,817 | 1,184.4 | 9,133 | 1.532× | 11.90 | 404.9 | 1 tool_calls |
| xarray | 16,937 | 1,733.7 | 9,769 | 1.676× | 11.57 | 557.9 | 1 tool_calls |
| Flask | 27,320 | 2,928.9 | 9,328 | 1.657× | 11.21 | 309.9 | 1 tool_calls |
| Requests | 55,232 | 6,708.1 | 8,234 | 1.612× | 11.86 | 404.1 | 1 tool_calls |
| Pooled | 110,306 | 12,555.1 | 8,786 | 1.624× | 11.63 | 389.2 | 4 tool_calls |

Ready capacity 265,536 tokens. All prompts had zero cached prefix tokens.

The two `p5-agent-c*` tags contain the clean build. Its attention operator internally caps batches at 1,024 rows. The supplemental `p5-best` runs exercise the Wave 5 single-chunk path. Both builds passed all six HTTP canaries at c1024. The GPU lease was released after the final run.

Option B accepts the observed precision tradeoff. The tagged Wave 7 benchmarks use `p5-best` for both target prefill and production HTTP.

## Acceptance gates

| GPU group | Result |
|---|---|
| ctest | passed |
| ops-golden | passed |
| e2e-golden | passed |
| runtime-golden | passed |
| dflash2-golden | passed |
| forge-host | passed |
| server | passed |

The original Wave 7 HTTP benchmark DSO and saved `p5-best` both had SHA-256 `6c8ec268375aeb1e4ad1f39fefefede60d84e51eccc3d4de45823bdbb3ec9e95`. The server selected its defaults through the Rust CLI and Request C ABI.

GPU golden checks used the segmented target and BF16 drafter matched to their independent fixtures. Production HTTP used the block-128 FP8 target unembed and drafter. The runtime and Rust config tests now require a 2,048 default and retain the configurable range 1–2,048. CTest passed 12/12. Runtime BF16 greedy and matched-reduction AR/DFlash 2 each matched 288/288. DFlash 2 matched all 49 short-math tokens. The server validated 18 templates and eight tokenizer fixtures. Operators, end-to-end, runtime, drafter and Forge reported 0 B measured loss. Local checks cover pytest, Cargo tests, formatting, lint and hygiene. The MoE fixture checks narrow dispatch at 16 and wide dispatch at 33 and 256; its wide RMS limit is 0.0105 with peak 0.13. The 47-row SWA fixture covers fresh keys and a window wrap with peak/RMS limits 0.004/0.0004 and minimum cosine 0.999997.

**Short-prefill boundary.** The original `p5-best` took the wide arithmetic path for the 24–27-token E2E prompts and matched 136/137 teacher-forced tokens on `short_code`. The corrected DSO (`15c170f0d85c566743bd2cb3b4addea745e6a36e485354a400d95d61f870ba5e`) selects reference arithmetic for 9–32 rows at launch. SWA preserves BF16 score rounding, natural-exponential softmax and the two-term BF16 PV product accumulated in FP32. NVFP4 Full attention accumulates QK in FP32 with unscaled Q. The specialized decode/verify paths handle up to eight rows. Above 32 rows, SWA PV and NVFP4 QK continue to use FP16 accumulation.

The dense production track matched **49/49** (`short_math`), **102/102** (`short_sky`) and **137/137** (`short_code`) under teacher forcing in both graph and eager execution. Their prefill last-logit relative L2 values were 0.005356, 0.007846 and 0.022421, respectively, against the existing 0.025 ceiling. Graph/eager maximum logit difference and E2E teardown loss were zero. All five local check groups and all seven GPU groups passed with the existing acceptance tolerances. [20261204T164944.457968Z-dev-check-f7ceed96](../../.runs/20261204T164944.457968Z-dev-check-f7ceed96.json) · [20261204T165309.714434Z-dev-check-cc476320](../../.runs/20261204T165309.714434Z-dev-check-cc476320.json)

SHA-256 matched all 20 original attention kernel instruction sections in the saved and rebuilt `sm_120a` cubins, including all four wide specializations and the decode/verify kernels. The two additional instantiations serve short prefill. An intermediate refactor with different wide instructions failed wide-output parity and was discarded. [20261204T164949.446001Z-dev-ssh-9f19199c](../../.runs/20261204T164949.446001Z-dev-ssh-9f19199c.json)

Paired Forge step-0 replay used `prefill-sol-base` through 32 rows and saved `p5-best` from 33 rows. All six widths matched logits, hidden output and recorded state bit-for-bit.

| Tokens | Reference median ms | Corrected median ms | Paired run |
|---:|---:|---:|---|
| 9 | 12.317 | 12.339 | [20261204T165316.987248Z-forge-ab-c622f143](../../.runs/20261204T165316.987248Z-forge-ab-c622f143.json) |
| 25 | 21.536 | 21.560 | [20261204T165319.243395Z-forge-ab-626db2f3](../../.runs/20261204T165319.243395Z-forge-ab-626db2f3.json) |
| 32 | 23.499 | 23.534 | [20261204T165321.566385Z-forge-ab-4d66d26e](../../.runs/20261204T165321.566385Z-forge-ab-4d66d26e.json) |
| 33 | 19.303 | 19.307 | [20261204T165323.702031Z-forge-ab-99adc585](../../.runs/20261204T165323.702031Z-forge-ab-99adc585.json) |
| 1,024 | 91.462 | 91.536 | [20261204T165330.937037Z-forge-ab-e76be3f6](../../.runs/20261204T165330.937037Z-forge-ab-e76be3f6.json) |
| 2,048 | 183.844 | 183.851 | [20261204T165343.551482Z-forge-ab-a6f6e9a5](../../.runs/20261204T165343.551482Z-forge-ab-a6f6e9a5.json) |

The corrected `@prefill-sol-agent48-boundary` repeat measured 149.97 s for 1,325,569 prompt tokens (8,839 tok/s). The paired corrected/original prefill latency ratio was 1.0030 (95% CI 0.9969–1.0149). [20261204T165654.637808Z-bench-run-f799b197](../../.runs/20261204T165654.637808Z-bench-run-f799b197.json) · [20261204T165655.439524Z-bench-compare-601708f0](../../.runs/20261204T165655.439524Z-bench-compare-601708f0.json)

Completion length, finish reason and speculative round count matched the original run on 48/48 prompts.

## Archive ledger

Canary, short, agent, and agent48 have tagged archives under `.runs/`. Temperature smoke and the supplemental Wave 6 no-archive measurements are tabulated above.

- fmt [20261204T162745.228180Z-dev-fmt-7f55a321](../../.runs/20261204T162745.228180Z-dev-fmt-7f55a321.json)
- fmt-fixtures [20261204T163742.595642Z-dev-fmt-0a0e1571](../../.runs/20261204T163742.595642Z-dev-fmt-0a0e1571.json)
- local1 [20261204T162821.586658Z-dev-check-9bd4bead](../../.runs/20261204T162821.586658Z-dev-check-9bd4bead.json)
- build [20261204T162829.010084Z-dev-build-100abfef](../../.runs/20261204T162829.010084Z-dev-build-100abfef.json)
- gpu [20261204T163128.660427Z-dev-check-3148f5b6](../../.runs/20261204T163128.660427Z-dev-check-3148f5b6.json)
- rebuild [20261204T163041.133222Z-dev-build-3b485b2a](../../.runs/20261204T163041.133222Z-dev-build-3b485b2a.json)
- gpu2 [20261204T163429.581525Z-dev-check-20df3278](../../.runs/20261204T163429.581525Z-dev-check-20df3278.json)
- prod-build [20261204T163431.243843Z-dev-build-d657a34d](../../.runs/20261204T163431.243843Z-dev-build-d657a34d.json)
- start [20261204T163435.187799Z-dev-serve-aa9f7000](../../.runs/20261204T163435.187799Z-dev-serve-aa9f7000.json)
- canary [20261204T163438.246570Z-bench-run-2a7dc0ec](../../.runs/20261204T163438.246570Z-bench-run-2a7dc0ec.json)
- short [20261204T163441.771553Z-bench-run-8132a95b](../../.runs/20261204T163441.771553Z-bench-run-8132a95b.json)
- agent [20261204T163538.131775Z-bench-run-22a205a3](../../.runs/20261204T163538.131775Z-bench-run-22a205a3.json)
- agent48 [20261204T163842.659440Z-bench-run-0de1e8df](../../.runs/20261204T163842.659440Z-bench-run-0de1e8df.json)
- compare-agent48 [20261204T163843.485025Z-bench-compare-90610098](../../.runs/20261204T163843.485025Z-bench-compare-90610098.json)
- compare-agent [20261204T163843.557013Z-bench-compare-bf7f3111](../../.runs/20261204T163843.557013Z-bench-compare-bf7f3111.json)
- stop [20261204T163843.340271Z-dev-serve-78513a8b](../../.runs/20261204T163843.340271Z-dev-serve-78513a8b.json)
- status [20261204T163846.631216Z-dev-status-4eb49499](../../.runs/20261204T163846.631216Z-dev-status-4eb49499.json)
- e2e-control [20261204T163917.095540Z-dev-ssh-b00de1f3](../../.runs/20261204T163917.095540Z-dev-ssh-b00de1f3.json)
- released [20261204T163920.401332Z-dev-status-eaf6f21d](../../.runs/20261204T163920.401332Z-dev-status-eaf6f21d.json)
- format-final [20261204T163922.468201Z-dev-fmt-d2700e8d](../../.runs/20261204T163922.468201Z-dev-fmt-d2700e8d.json)
- local-final [20261204T163953.099623Z-dev-check-595b70e8](../../.runs/20261204T163953.099623Z-dev-check-595b70e8.json)

- [ab-short-verify](../../.runs/20261204T161749.268003Z-forge-ab-b79614f1.json)
- [ab-4096](../../.runs/20261204T161640.880988Z-forge-ab-975d70a3.json)
- [kld-best](../../.runs/20261204T161747.629166Z-weights-kld-6740a5e9.json)
- [kld-exact](../../.runs/20261204T161856.183284Z-weights-kld-73b2b42a.json)
- [kld-attention-exact](../../.runs/20261204T162005.266924Z-weights-kld-d6edb026.json)
- [ready-clean-1024](../../.runs/20261204T162054.715298Z-dev-serve-55ddbec7.json)
- [clean-1024](../../.runs/20261204T162115.102366Z-bench-run-e97539d0.json)
- [ready-clean-2048](../../.runs/20261204T162119.553628Z-dev-serve-912792f5.json)
- [clean-2048](../../.runs/20261204T162137.296331Z-bench-run-6b1c4323.json)
